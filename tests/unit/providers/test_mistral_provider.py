import base64
import json
from inspect import signature
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import BaseModel

from any_llm.exceptions import UnsupportedParameterError
from any_llm.providers.mistral.utils import (
    _create_mistral_completion_from_response,
    _create_openai_chunk_from_mistral_chunk,
    _patch_messages,
    _service_tier_from_usage,
)
from any_llm.types.completion import CompletionParams, ReasoningEffort

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@pytest.mark.parametrize("arguments", [{}, {"city": "東京"}, "", "{}", '{"city":'])
def test_completion_preserves_tool_arguments(arguments: dict[str, Any] | str) -> None:
    from mistralai.client.models import ChatCompletionResponse

    response = ChatCompletionResponse.model_validate(
        {
            "id": "chatcmpl-tool-arguments",
            "object": "chat.completion",
            "model": "mistral-small-latest",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{"id": "call_1", "function": {"name": "lookup", "arguments": arguments}}],
                    },
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
    )

    completion = _create_mistral_completion_from_response(response, model="mistral-small-latest")

    tool_calls = completion.choices[0].message.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 1
    tool_call = tool_calls[0]
    assert tool_call.type == "function"
    assert tool_call.id == "call_1"
    assert tool_call.function.name == "lookup"
    if isinstance(arguments, dict):
        assert json.loads(tool_call.function.arguments) == arguments
    else:
        assert tool_call.function.arguments == arguments


@pytest.mark.parametrize("arguments", [{}, {"city": "東京"}, "", "{}", '{"city":'])
def test_streaming_preserves_tool_arguments(arguments: dict[str, Any] | str) -> None:
    from mistralai.client.models import CompletionEvent

    event = CompletionEvent.model_validate(
        {
            "data": {
                "id": "chatcmpl-tool-arguments",
                "model": "mistral-small-latest",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "index": 2,
                                    "function": {"name": "lookup", "arguments": arguments},
                                }
                            ]
                        },
                    }
                ],
            }
        }
    )

    chunk = _create_openai_chunk_from_mistral_chunk(event)

    tool_calls = chunk.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 1
    tool_call = tool_calls[0]
    assert tool_call.type == "function"
    assert tool_call.id == "call_1"
    assert tool_call.index == 2
    assert tool_call.function is not None
    assert tool_call.function.name == "lookup"
    if isinstance(arguments, dict):
        assert tool_call.function.arguments is not None
        assert json.loads(tool_call.function.arguments) == arguments
    else:
        assert tool_call.function.arguments == arguments


def test_streaming_keeps_argument_fragments_that_follow_a_calls_first_delta() -> None:
    """DeepSeek on Mistral sends the id and name once, then fragments with ``id=None`` and ``name=""``."""
    from mistralai.client.models import CompletionEvent

    def event(tool_call: dict[str, Any]) -> CompletionEvent:
        return CompletionEvent.model_validate(
            {
                "data": {
                    "id": "chatcmpl-1",
                    "model": "deepseek-v4-1-flash-1017",
                    "created": 1,
                    "choices": [{"index": 0, "finish_reason": None, "delta": {"tool_calls": [tool_call]}}],
                }
            }
        )

    deltas = [
        {"id": "chatcmpl-tool-1", "index": 0, "function": {"name": "Bash", "arguments": ""}},
        {"index": 0, "function": {"name": "", "arguments": '{"command": '}},
        {"index": 0, "function": {"name": "", "arguments": ""}},
        {"index": 0, "function": {"name": "", "arguments": '"ls"}'}},
    ]
    converted = [_create_openai_chunk_from_mistral_chunk(event(delta)).choices[0].delta.tool_calls for delta in deltas]

    assert converted[2] == []
    fragments = [tool_call for tool_calls in converted for tool_call in tool_calls or []]
    first, *rest = fragments
    assert (first.id, first.type, first.function and first.function.name) == ("chatcmpl-tool-1", "function", "Bash")
    assert all(f.id is None and f.type is None and f.function and f.function.name is None for f in rest)
    assert all(f.index == 0 for f in fragments)
    assert "".join(f.function.arguments or "" for f in fragments if f.function) == '{"command": "ls"}'


@pytest.mark.parametrize("tool_fields", [{}, {"tool_calls": None}, {"tool_calls": []}])
def test_converters_preserve_absent_tool_calls(tool_fields: dict[str, Any]) -> None:
    from mistralai.client.models import ChatCompletionResponse, CompletionEvent

    response = ChatCompletionResponse.model_validate(
        {
            "id": "chatcmpl-no-tools",
            "object": "chat.completion",
            "model": "mistral-small-latest",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hello", **tool_fields},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
    )
    event = CompletionEvent.model_validate(
        {
            "data": {
                "id": "chatcmpl-no-tools",
                "model": "mistral-small-latest",
                "created": 1,
                "choices": [{"index": 0, "finish_reason": None, "delta": {"content": "Hello", **tool_fields}}],
            }
        }
    )

    completion = _create_mistral_completion_from_response(response, model="mistral-small-latest")
    chunk = _create_openai_chunk_from_mistral_chunk(event)

    assert completion.choices[0].message.tool_calls is None
    assert completion.choices[0].message.content == "Hello"
    assert chunk.choices[0].delta.tool_calls is None
    assert chunk.choices[0].delta.content == "Hello"


def test_patch_messages_noop_when_no_tool_before_user() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]
    out = _patch_messages(messages)
    assert out == messages


def test_patch_messages_inserts_assistant_ok_between_tool_and_user() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "tool-output"},
        {"role": "user", "content": "next-question"},
    ]
    out = _patch_messages(messages)
    assert out == [
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "tool-output"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "next-question"},
    ]


def test_patch_messages_multiple_insertions() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "t1"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "assistant", "content": "a2", "tool_calls": [{}]},
        {"role": "tool", "content": "t2"},
        {"role": "user", "content": "u2"},
    ]
    out = _patch_messages(messages)
    assert out == [
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "t1"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "assistant", "content": "a2", "tool_calls": [{}]},
        {"role": "tool", "content": "t2"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "u2"},
    ]


def test_patch_messages_no_insertion_when_tool_at_end() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "t"},
    ]
    out = _patch_messages(messages)
    assert out == messages


def test_patch_messages_no_insertion_when_next_not_user() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "t"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "u"},
    ]
    out = _patch_messages(messages)
    assert out == messages


def test_patch_messages_with_multiple_valid_tool_calls() -> None:
    """Test patching with multiple consecutive tool calls followed by a user message."""
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "t1"},
        {"role": "assistant", "content": "a2", "tool_calls": [{}]},
        {"role": "tool", "content": "t2"},
        {"role": "user", "content": "u1"},
    ]
    out = _patch_messages(messages)
    assert out == [
        {"role": "assistant", "content": "a1", "tool_calls": [{}]},
        {"role": "tool", "content": "t1"},
        {"role": "assistant", "content": "a2", "tool_calls": [{}]},
        {"role": "tool", "content": "t2"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "u1"},
    ]


@pytest.mark.parametrize(
    "reasoning",
    ["thought hard", {"content": "thought hard"}],
    ids=["serialized-string", "object-form"],
)
def test_patch_messages_rebuilds_thinking_chunk_for_replay(reasoning: Any) -> None:
    """Reasoning normalized onto `reasoning` must be folded back into a Mistral ThinkChunk."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "the answer", "reasoning": reasoning},
        {"role": "user", "content": "u2"},
    ]
    out = _patch_messages(messages)
    assert out[1]["content"] == [
        {"type": "thinking", "thinking": [{"type": "text", "text": "thought hard"}]},
        {"type": "text", "text": "the answer"},
    ]


def test_patch_messages_replays_thinking_from_messages_bridge() -> None:
    """A `thinking` block replayed through the Messages API arrives as `reasoning_content`."""
    from any_llm.utils.messages_compat import _convert_message_to_openai

    (assistant,) = _convert_message_to_openai(
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "thought hard", "signature": "sig"},
                {"type": "tool_use", "id": "call_1", "name": "read", "input": {"path": "a.txt"}},
            ],
        }
    )
    out = _patch_messages([{"role": "user", "content": "u1"}, assistant])
    assert out[1]["content"] == [{"type": "thinking", "thinking": [{"type": "text", "text": "thought hard"}]}]
    assert out[1]["tool_calls"] == assistant["tool_calls"]


@pytest.mark.parametrize("content", [[], [{"type": "text", "text": ""}]], ids=["empty-list", "empty-text-part"])
def test_patch_messages_rebuilds_thinking_chunk_when_content_is_an_empty_list(content: list[Any]) -> None:
    messages: list[dict[str, Any]] = [{"role": "assistant", "content": content, "reasoning_content": "thought hard"}]
    out = _patch_messages(messages)
    assert out[0]["content"] == [{"type": "thinking", "thinking": [{"type": "text", "text": "thought hard"}]}]


def test_patch_messages_prefers_reasoning_over_reasoning_content() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "a1", "reasoning": "from reasoning", "reasoning_content": "other"},
    ]
    out = _patch_messages(messages)
    assert out[0]["content"][0] == {"type": "thinking", "thinking": [{"type": "text", "text": "from reasoning"}]}


def test_patch_messages_replays_thinking_signature_from_extra_content() -> None:
    """A signature captured off the response has to be replayed with the thinking block."""
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "the answer",
            "reasoning": "thought hard",
            "extra_content": {"mistral": {"signature": "sig-abc"}},
        },
    ]
    out = _patch_messages(messages)
    assert out[0]["content"][0] == {
        "type": "thinking",
        "thinking": [{"type": "text", "text": "thought hard"}],
        "signature": "sig-abc",
    }


def test_patch_messages_rebuilds_thinking_chunk_without_text_when_content_empty() -> None:
    """A reasoning-only assistant turn yields a thinking chunk and no empty text chunk."""
    messages: list[dict[str, Any]] = [{"role": "assistant", "content": None, "reasoning": "thought hard"}]
    out = _patch_messages(messages)
    assert out[0]["content"] == [{"type": "thinking", "thinking": [{"type": "text", "text": "thought hard"}]}]


def test_patch_messages_leaves_prechunked_content_untouched() -> None:
    """Caller-supplied provider-native chunks are trusted rather than merged into."""
    prechunked = [{"type": "text", "text": "already chunked"}]
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": prechunked, "reasoning": "thought hard"},
    ]
    out = _patch_messages(messages)
    assert out[0]["content"] == prechunked


def test_patch_messages_ignores_unusable_reasoning_shapes() -> None:
    """An absent or malformed `reasoning` value leaves the message alone."""
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "a1"},
        {"role": "assistant", "content": "a2", "reasoning": None},
        {"role": "assistant", "content": "a3", "reasoning": {"nope": "wrong-key"}},
        {"role": "assistant", "content": "a4", "reasoning": ""},
    ]
    out = _patch_messages(messages)
    assert out == messages


def test_patch_messages_does_not_mutate_input_messages() -> None:
    """Rebuilding content must not write back into the caller's message dicts."""
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "the answer", "reasoning": "thought hard"},
    ]
    _patch_messages(messages)
    assert messages == [{"role": "assistant", "content": "the answer", "reasoning": "thought hard"}]


def test_patch_messages_rebuilds_thinking_and_still_inserts_assistant_ok() -> None:
    """The thinking rebuild composes with the tool-message "OK" insertion."""
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "a1", "reasoning": "thought hard", "tool_calls": [{}]},
        {"role": "tool", "content": "t1"},
        {"role": "user", "content": "u1"},
    ]
    out = _patch_messages(messages)
    assert out[0]["content"] == [
        {"type": "thinking", "thinking": [{"type": "text", "text": "thought hard"}]},
        {"type": "text", "text": "a1"},
    ]
    assert out[0]["tool_calls"] == [{}]
    assert out[2] == {"role": "assistant", "content": "OK"}


@pytest.mark.parametrize(
    "empty_assistant",
    [
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": None},
        {"role": "assistant"},
        {"role": "assistant", "content": []},
        {"role": "assistant", "content": [{"type": "text", "text": ""}, {"type": "text"}]},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "assistant", "content": "", "tool_calls": None, "reasoning": ""},
    ],
)
def test_patch_messages_drops_trailing_empty_assistant_message(empty_assistant: dict[str, Any]) -> None:
    """Mistral rejects a conversation ending in an empty assistant turn, so it is dropped."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        empty_assistant,
    ]
    out = _patch_messages(messages)
    assert out == messages[:2]


def test_patch_messages_drops_empty_assistant_message_mid_conversation() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "u2"},
    ]
    out = _patch_messages(messages)
    assert out == [{"role": "user", "content": "u1"}, {"role": "user", "content": "u2"}]


@pytest.mark.parametrize(
    "assistant",
    [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": ""}, {"type": "image_url", "image_url": "x"}]},
        {"role": "assistant", "content": ["not-a-dict-part"]},
        {"role": "assistant", "content": {"unexpected": "shape"}},
    ],
)
def test_patch_messages_keeps_assistant_message_that_carries_something(assistant: dict[str, Any]) -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "u"}, assistant]
    out = _patch_messages(messages)
    assert out == messages


def test_patch_messages_keeps_reasoning_only_assistant_message() -> None:
    """An assistant turn with only a reasoning trace is rebuilt into a thinking chunk, not dropped."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "reasoning": "thought hard"},
    ]
    out = _patch_messages(messages)
    assert len(out) == 2
    assert out[1]["content"] == [{"type": "thinking", "thinking": [{"type": "text", "text": "thought hard"}]}]


def test_patch_messages_keeps_empty_content_on_non_assistant_roles() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": ""},
        {"role": "tool", "content": ""},
    ]
    out = _patch_messages(messages)
    assert out == messages


def test_patch_messages_inserts_assistant_ok_when_dropped_message_separated_tool_and_user() -> None:
    """Dropping an empty assistant between a tool and user turn still yields the "OK" bridge."""
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1"}]},
        {"role": "tool", "content": "t1"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "u1"},
    ]
    out = _patch_messages(messages)
    assert out == [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1"}]},
        {"role": "tool", "content": "t1"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "u1"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_drops_trailing_empty_assistant_message(stream: bool) -> None:
    """Both the completion and streaming paths send Mistral the filtered messages."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    async def mock_stream(*args: Any, **kwargs: Any) -> Any:
        async def async_iter() -> Any:
            return
            yield

        return async_iter()

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response"),
    ):
        provider = MistralProvider(api_key="test-api-key")
        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())
        mocked_mistral.return_value.chat.stream_async = AsyncMock(side_effect=mock_stream)

        result = await provider._acompletion(
            CompletionParams(
                model_id="mistral-small-latest",
                messages=[
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": ""},
                ],
                stream=stream,
            ),
        )

        if stream:
            async for _ in cast("AsyncIterator[Any]", result):
                pass
            call_kwargs = mocked_mistral.return_value.chat.stream_async.call_args[1]
        else:
            call_kwargs = mocked_mistral.return_value.chat.complete_async.call_args[1]

        assert call_kwargs["messages"] == [{"role": "user", "content": "Hello"}]


class StructuredOutput(BaseModel):
    foo: str
    bar: int


openai_json_schema = {
    "type": "json_schema",
    "json_schema": {
        "name": "StructuredOutput",
        "schema": {**StructuredOutput.model_json_schema(), "additionalProperties": False},
        "strict": True,
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_format",
    [
        StructuredOutput,
        openai_json_schema,
    ],
    ids=["pydantic_model", "openai_json_schema"],
)
async def test_response_format(response_format: Any) -> None:
    """Test that response_format is properly converted for both Pydantic and dict formats."""
    pytest.importorskip("mistralai")
    from mistralai.client.models.responseformat import ResponseFormat

    from any_llm.providers.mistral.mistral import MistralProvider

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response") as mock_converter,
    ):
        provider = MistralProvider(api_key="test-api-key")

        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())
        mock_converter.return_value = Mock()

        await provider._acompletion(
            CompletionParams(
                model_id="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=response_format,
            ),
        )

        completion_call_kwargs = mocked_mistral.return_value.chat.complete_async.call_args[1]
        assert "response_format" in completion_call_kwargs

        response_format_arg = completion_call_kwargs["response_format"]
        # response_format_from_pydantic_model returns a dict for Pydantic models;
        # dict inputs go through ResponseFormat.model_validate and return a model.
        if isinstance(response_format_arg, dict):
            assert response_format_arg["type"] == "json_schema"
            assert response_format_arg["json_schema"]["name"] == "StructuredOutput"
            assert response_format_arg["json_schema"]["strict"] is True
            assert response_format_arg["json_schema"]["schema"]["type"] == "object"
        else:
            assert isinstance(response_format_arg, ResponseFormat)
            assert response_format_arg.type == "json_schema"
            assert response_format_arg.json_schema.name == "StructuredOutput"  # type: ignore[union-attr]
            assert response_format_arg.json_schema.strict is True  # type: ignore[union-attr]

            expected_schema = {
                "properties": {
                    "foo": {"title": "Foo", "type": "string"},
                    "bar": {"title": "Bar", "type": "integer"},
                },
                "required": ["foo", "bar"],
                "title": "StructuredOutput",
                "type": "object",
                "additionalProperties": False,
            }
            assert response_format_arg.json_schema.schema_definition == expected_schema  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_response_format_dataclass() -> None:
    """Test that dataclass response_format is properly converted for Mistral."""
    from dataclasses import dataclass

    pytest.importorskip("mistralai")
    from mistralai.client.models.responseformat import ResponseFormat

    from any_llm.providers.mistral.mistral import MistralProvider

    @dataclass
    class DataclassOutput:
        foo: str
        bar: int

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response") as mock_converter,
    ):
        provider = MistralProvider(api_key="test-api-key")

        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())
        mock_converter.return_value = Mock()

        await provider._acompletion(
            CompletionParams(
                model_id="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=DataclassOutput,
            ),
        )

        completion_call_kwargs = mocked_mistral.return_value.chat.complete_async.call_args[1]
        assert "response_format" in completion_call_kwargs

        response_format_arg = completion_call_kwargs["response_format"]
        if isinstance(response_format_arg, dict):
            assert response_format_arg["type"] == "json_schema"
            assert response_format_arg["json_schema"]["name"] == "DataclassOutput"
        else:
            assert isinstance(response_format_arg, ResponseFormat)
            assert response_format_arg.type == "json_schema"
            assert response_format_arg.json_schema.name == "DataclassOutput"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_user_parameter_excluded() -> None:
    """Test that the 'user' parameter is excluded when calling Mistral API."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response") as mock_converter,
    ):
        provider = MistralProvider(api_key="test-api-key")

        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())
        mock_converter.return_value = Mock()

        # Call with 'user' parameter (OpenAI-compatible)
        await provider._acompletion(
            CompletionParams(
                model_id="mistral-small-latest",
                messages=[{"role": "user", "content": "Hello"}],
                user="user-123",  # This should be excluded
                temperature=0.7,  # This should be included
            ),
        )

        # Verify the call was made
        completion_call_kwargs = mocked_mistral.return_value.chat.complete_async.call_args[1]

        # Assert 'user' parameter is NOT passed to Mistral API
        assert "user" not in completion_call_kwargs, "The 'user' parameter should be excluded for Mistral API"

        # Assert other parameters are still passed correctly
        assert completion_call_kwargs["model"] == "mistral-small-latest"
        assert completion_call_kwargs["temperature"] == 0.7
        assert len(completion_call_kwargs["messages"]) == 1


_TEMPERATURE_ERROR = json.dumps(
    {"message": "temperature is controlled by reasoning_effort for this model; omit it or use 1.0."}
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_mistral_retries_without_rejected_temperature(stream: bool) -> None:
    from mistralai.client.errors import SDKError

    from any_llm.providers.mistral.mistral import MistralProvider

    rejection = SDKError("API error occurred", Mock(status_code=400, headers={}), _TEMPERATURE_ERROR)
    chat = AsyncMock(side_effect=[rejection, AsyncMock()])
    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as client,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response"),
    ):
        provider = MistralProvider(api_key="test-api-key")
        if stream:
            client.return_value.chat.stream_async = chat
        else:
            client.return_value.chat.complete_async = chat
        result = await provider._acompletion(
            CompletionParams(
                model_id="mistral-medium-3-5",
                messages=[{"role": "user", "content": "Hello"}],
                stream=stream,
                reasoning_effort="medium",
                temperature=0.0,
            )
        )
        if stream:
            async for _ in cast("AsyncIterator[Any]", result):
                pass

    first, retry = chat.await_args_list
    assert first.kwargs["temperature"] == 0.0
    assert retry.kwargs["reasoning_effort"] == "high"
    assert retry.kwargs == {key: value for key, value in first.kwargs.items() if key != "temperature"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "temperature", "attempts"),
    [
        (400, _TEMPERATURE_ERROR, None, 1),
        (400, _TEMPERATURE_ERROR, 1.0, 1),
        (500, _TEMPERATURE_ERROR, 0.5, 1),
        (400, '{"message":"invalid tools"}', 0.5, 1),
        (400, "bad request", 0.5, 1),
        (400, _TEMPERATURE_ERROR, 0.5, 2),
    ],
)
async def test_mistral_propagates_chat_rejection(
    status: int, body: str, temperature: float | None, attempts: int
) -> None:
    from mistralai.client.errors import SDKError

    from any_llm.providers.mistral.mistral import _start_chat

    rejection = SDKError("API error occurred", Mock(status_code=status, headers={}), body)
    chat = AsyncMock(side_effect=rejection)
    with pytest.raises(SDKError) as caught:
        await _start_chat(chat, temperature=temperature)
    assert caught.value is rejection
    assert chat.await_count == attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_effort", ["auto", "none"])
async def test_reasoning_effort_filtered_out(reasoning_effort: str) -> None:
    """Mistral Small omits both auto and none."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response") as mock_converter,
    ):
        provider = MistralProvider(api_key="test-api-key")

        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())
        mock_converter.return_value = Mock()

        await provider._acompletion(
            CompletionParams(
                model_id="mistral-small-latest",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            ),
        )

        completion_call_kwargs = mocked_mistral.return_value.chat.complete_async.call_args[1]
        assert "reasoning_effort" not in completion_call_kwargs
        assert "prompt_mode" not in completion_call_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "reasoning_effort", "expected"),
    [
        ("mistral-large-4", "low", "low"),
        ("mistral-large-4-0", "medium", "medium"),
        ("mistral-large-latest", "none", "low"),
        ("mistral-large", "minimal", "low"),
        ("mistral-large-4", "high", "high"),
        ("mistral-large-4", "xhigh", "high"),
        ("mistral-large-4", "max", "high"),
        ("mistral-large-4", "auto", None),
        ("mistral-large-4", None, None),
        ("mistral-5-flash", "low", "high"),
        *[
            (model, effort, "high")
            for model in ("mistral-medium-3-5", "magistral-medium-latest")
            for effort in ("minimal", "low", "medium", "high", "xhigh", "max")
        ],
    ],
)
async def test_reasoning_effort_sent_to_mistral(
    model_id: str, reasoning_effort: ReasoningEffort | None, expected: str | None
) -> None:
    """Check the outgoing SDK call for models with different supported efforts."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response") as mock_converter,
    ):
        provider = MistralProvider(api_key="test-api-key")

        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())
        mock_converter.return_value = Mock()

        await provider._acompletion(
            CompletionParams(
                model_id=model_id,
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,
            ),
        )

        completion_call_kwargs = mocked_mistral.return_value.chat.complete_async.call_args[1]
        if expected is None:
            assert "reasoning_effort" not in completion_call_kwargs
        else:
            assert completion_call_kwargs["reasoning_effort"] == expected
        assert "prompt_mode" not in completion_call_kwargs


@pytest.mark.asyncio
async def test_explicit_prompt_mode_kwarg_passes_through() -> None:
    """A caller-supplied prompt_mode still reaches the SDK, for callers on a model that takes it."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response") as mock_converter,
    ):
        provider = MistralProvider(api_key="test-api-key")

        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())
        mock_converter.return_value = Mock()

        await provider._acompletion(
            CompletionParams(
                model_id="magistral-medium-latest",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="low",
            ),
            prompt_mode="reasoning",
        )

        completion_call_kwargs = mocked_mistral.return_value.chat.complete_async.call_args[1]
        assert completion_call_kwargs["prompt_mode"] == "reasoning"


@pytest.mark.asyncio
async def test_user_parameter_excluded_streaming() -> None:
    """Test that the 'user' parameter is excluded in streaming mode."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
    ):
        provider = MistralProvider(api_key="test-api-key")

        # Create a properly structured mock chunk
        mock_delta = Mock()
        mock_delta.content = "test"
        mock_delta.role = "assistant"
        mock_delta.tool_calls = None

        mock_choice = Mock()
        mock_choice.delta = mock_delta
        mock_choice.index = 0
        mock_choice.finish_reason = "stop"

        mock_chunk = Mock()
        mock_chunk.data = Mock()
        mock_chunk.data.choices = [mock_choice]
        mock_chunk.data.id = "test-id"
        mock_chunk.data.model = "mistral-small-latest"
        mock_chunk.data.created = 1234567890
        mock_chunk.data.usage = None  # No usage in streaming chunks

        # Mock streaming response
        async def mock_stream(*args: Any, **kwargs: Any) -> Any:
            async def async_iter() -> Any:
                yield mock_chunk

            return async_iter()

        mocked_mistral.return_value.chat.stream_async = AsyncMock(side_effect=mock_stream)

        # Call with 'user' parameter in streaming mode
        result = await provider._acompletion(
            CompletionParams(
                model_id="mistral-small-latest",
                messages=[{"role": "user", "content": "Hello"}],
                user="user-123",  # This should be excluded
                stream=True,
            ),
        )

        # Consume the stream to trigger the API call
        stream = cast("AsyncIterator[Any]", result)
        async for _ in stream:
            pass

        # Verify the call was made
        stream_call_kwargs = mocked_mistral.return_value.chat.stream_async.call_args[1]

        # Assert 'user' parameter is NOT passed to Mistral API
        assert "user" not in stream_call_kwargs, "The 'user' parameter should be excluded in streaming mode"


def test_convert_batch_job_to_openai_success_status() -> None:
    """Test converting a successful Mistral batch job to OpenAI format."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _convert_batch_job_to_openai

    mock_batch_job = Mock()
    mock_batch_job.id = "batch-123"
    mock_batch_job.input_files = ["file-abc"]
    mock_batch_job.endpoint = "/v1/chat/completions"
    mock_batch_job.status = Mock(value="SUCCESS")
    mock_batch_job.created_at = 1700000000
    mock_batch_job.total_requests = 10
    mock_batch_job.completed_requests = 10
    mock_batch_job.succeeded_requests = 9
    mock_batch_job.failed_requests = 1
    mock_batch_job.errors = []
    mock_batch_job.metadata = {"test": "value"}
    mock_batch_job.output_file = "output-file-123"
    mock_batch_job.error_file = None
    mock_batch_job.started_at = 1700000100
    mock_batch_job.completed_at = 1700000200

    result = _convert_batch_job_to_openai(mock_batch_job)

    assert result.id == "batch-123"
    assert result.input_file_id == "file-abc"
    assert result.endpoint == "/v1/chat/completions"
    assert result.status == "completed"
    assert result.created_at == 1700000000
    assert result.request_counts is not None
    assert result.request_counts.total == 10
    assert result.request_counts.completed == 10
    assert result.request_counts.failed == 1
    assert result.output_file_id == "output-file-123"
    assert result.in_progress_at == 1700000100
    assert result.completed_at == 1700000200
    assert result.metadata == {"test": "value"}


def test_convert_batch_job_to_openai_queued_status() -> None:
    """Test converting a queued Mistral batch job to OpenAI format."""
    pytest.importorskip("mistralai")
    from mistralai.client.types.basemodel import Unset

    from any_llm.providers.mistral.utils import _convert_batch_job_to_openai

    mock_batch_job = Mock()
    mock_batch_job.id = "batch-456"
    mock_batch_job.input_files = ["file-xyz"]
    mock_batch_job.endpoint = "/v1/embeddings"
    mock_batch_job.status = Mock(value="QUEUED")
    mock_batch_job.created_at = 1700000000
    mock_batch_job.total_requests = 5
    mock_batch_job.completed_requests = 0
    mock_batch_job.succeeded_requests = 0
    mock_batch_job.failed_requests = 0
    mock_batch_job.errors = []
    mock_batch_job.metadata = Unset()
    mock_batch_job.output_file = Unset()
    mock_batch_job.error_file = Unset()
    mock_batch_job.started_at = Unset()
    mock_batch_job.completed_at = Unset()

    result = _convert_batch_job_to_openai(mock_batch_job)

    assert result.id == "batch-456"
    assert result.status == "validating"
    assert result.output_file_id is None
    assert result.in_progress_at is None
    assert result.completed_at is None
    assert result.metadata is None


def test_convert_batch_job_status_mapping() -> None:
    """Test all status mappings from Mistral to OpenAI."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _MISTRAL_TO_OPENAI_STATUS_MAP

    expected_mappings = {
        "QUEUED": "validating",
        "RUNNING": "in_progress",
        "SUCCESS": "completed",
        "FAILED": "failed",
        "TIMEOUT_EXCEEDED": "expired",
        "CANCELLATION_REQUESTED": "cancelling",
        "CANCELLED": "cancelled",
    }

    for mistral_status, openai_status in expected_mappings.items():
        assert _MISTRAL_TO_OPENAI_STATUS_MAP[mistral_status] == openai_status


def test_convert_batch_jobs_list() -> None:
    """Test converting a list of Mistral batch jobs."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _convert_batch_jobs_list

    mock_job1 = Mock()
    mock_job1.id = "batch-1"
    mock_job1.input_files = ["file-1"]
    mock_job1.endpoint = "/v1/chat/completions"
    mock_job1.status = Mock(value="SUCCESS")
    mock_job1.created_at = 1700000000
    mock_job1.total_requests = 5
    mock_job1.completed_requests = 5
    mock_job1.succeeded_requests = 5
    mock_job1.failed_requests = 0
    mock_job1.errors = []
    mock_job1.metadata = None
    mock_job1.output_file = None
    mock_job1.error_file = None
    mock_job1.started_at = None
    mock_job1.completed_at = None

    mock_job2 = Mock()
    mock_job2.id = "batch-2"
    mock_job2.input_files = ["file-2"]
    mock_job2.endpoint = "/v1/embeddings"
    mock_job2.status = Mock(value="RUNNING")
    mock_job2.created_at = 1700001000
    mock_job2.total_requests = 10
    mock_job2.completed_requests = 3
    mock_job2.succeeded_requests = 3
    mock_job2.failed_requests = 0
    mock_job2.errors = []
    mock_job2.metadata = None
    mock_job2.output_file = None
    mock_job2.error_file = None
    mock_job2.started_at = None
    mock_job2.completed_at = None

    mock_batch_jobs = Mock()
    mock_batch_jobs.data = [mock_job1, mock_job2]

    result = _convert_batch_jobs_list(mock_batch_jobs)

    assert len(result) == 2
    assert result[0].id == "batch-1"
    assert result[0].status == "completed"
    assert result[1].id == "batch-2"
    assert result[1].status == "in_progress"


def test_convert_batch_jobs_list_empty() -> None:
    """Test converting an empty batch jobs list."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _convert_batch_jobs_list

    mock_batch_jobs = Mock()
    mock_batch_jobs.data = None

    result = _convert_batch_jobs_list(mock_batch_jobs)

    assert result == []


def test_convert_batch_job_unknown_status_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Test that unknown Mistral status logs a warning."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _convert_batch_job_to_openai

    mock_batch_job = Mock()
    mock_batch_job.id = "batch-unknown"
    mock_batch_job.input_files = ["file-abc"]
    mock_batch_job.endpoint = "/v1/chat/completions"
    mock_batch_job.status = Mock(value="UNKNOWN_STATUS")  # Unknown status
    mock_batch_job.created_at = 1700000000
    mock_batch_job.total_requests = 5
    mock_batch_job.completed_requests = 0
    mock_batch_job.succeeded_requests = 0
    mock_batch_job.failed_requests = 0
    mock_batch_job.errors = []
    mock_batch_job.metadata = None
    mock_batch_job.output_file = None
    mock_batch_job.error_file = None
    mock_batch_job.started_at = None
    mock_batch_job.completed_at = None

    result = _convert_batch_job_to_openai(mock_batch_job)

    assert result.status == "in_progress"  # Falls back to in_progress
    assert "Unknown Mistral batch status" in caplog.text
    assert "UNKNOWN_STATUS" in caplog.text


def test_convert_batch_job_with_timeout_hours() -> None:
    """Test that timeout_hours is converted to completion_window."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _convert_batch_job_to_openai

    mock_batch_job = Mock()
    mock_batch_job.id = "batch-timeout"
    mock_batch_job.input_files = ["file-abc"]
    mock_batch_job.endpoint = "/v1/chat/completions"
    mock_batch_job.status = Mock(value="SUCCESS")
    mock_batch_job.created_at = 1700000000
    mock_batch_job.total_requests = 5
    mock_batch_job.completed_requests = 5
    mock_batch_job.succeeded_requests = 5
    mock_batch_job.failed_requests = 0
    mock_batch_job.errors = []
    mock_batch_job.metadata = None
    mock_batch_job.output_file = None
    mock_batch_job.error_file = None
    mock_batch_job.started_at = None
    mock_batch_job.completed_at = None
    mock_batch_job.timeout_hours = 48  # Custom timeout

    result = _convert_batch_job_to_openai(mock_batch_job)

    assert result.completion_window == "48h"


@pytest.mark.asyncio
async def test_create_batch_empty_file() -> None:
    """Test creating a batch job with an empty file raises ValueError."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_upload_response = Mock()
        mock_upload_response.id = "uploaded-file-123"
        mocked_mistral.return_value.files.upload_async = AsyncMock(return_value=mock_upload_response)

        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write("")  # Empty file
            tmp_path = f.name

        try:
            with pytest.raises(ValueError, match="Input file is empty"):
                await provider._acreate_batch(
                    input_file_path=tmp_path,
                    endpoint="/v1/chat/completions",
                )
        finally:
            import os

            os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_create_batch_invalid_json() -> None:
    """Test creating a batch job with invalid JSON raises ValueError."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_upload_response = Mock()
        mock_upload_response.id = "uploaded-file-123"
        mocked_mistral.return_value.files.upload_async = AsyncMock(return_value=mock_upload_response)

        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write("not valid json {{{")
            tmp_path = f.name

        try:
            with pytest.raises(ValueError, match="Invalid JSONL format in first line"):
                await provider._acreate_batch(
                    input_file_path=tmp_path,
                    endpoint="/v1/chat/completions",
                )
        finally:
            import os

            os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_create_batch_missing_model() -> None:
    """Test creating a batch job without model in JSONL raises ValueError."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_upload_response = Mock()
        mock_upload_response.id = "uploaded-file-123"
        mocked_mistral.return_value.files.upload_async = AsyncMock(return_value=mock_upload_response)

        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"custom_id": "1", "body": {"messages": []}}\n')  # No model in body
            tmp_path = f.name

        try:
            with pytest.raises(ValueError, match="Model not found in JSONL body"):
                await provider._acreate_batch(
                    input_file_path=tmp_path,
                    endpoint="/v1/chat/completions",
                )
        finally:
            import os

            os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_create_batch_with_explicit_model() -> None:
    """Test creating a batch job with explicit model kwarg bypasses JSONL extraction."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_upload_response = Mock()
        mock_upload_response.id = "uploaded-file-123"

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-789"
        mock_batch_job.input_files = ["uploaded-file-123"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="QUEUED")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 1
        mock_batch_job.completed_requests = 0
        mock_batch_job.succeeded_requests = 0
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = None
        mock_batch_job.error_file = None
        mock_batch_job.started_at = None
        mock_batch_job.completed_at = None

        mocked_mistral.return_value.files.upload_async = AsyncMock(return_value=mock_upload_response)
        mocked_mistral.return_value.batch.jobs.create_async = AsyncMock(return_value=mock_batch_job)

        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"custom_id": "1", "body": {"messages": []}}\n')  # No model, but we pass it explicitly
            tmp_path = f.name

        try:
            result = await provider._acreate_batch(
                input_file_path=tmp_path,
                endpoint="/v1/chat/completions",
                model="mistral-small-latest",  # Explicit model
            )

            assert result.id == "batch-789"
            # Verify model was passed to create_async
            create_call_kwargs = mocked_mistral.return_value.batch.jobs.create_async.call_args[1]
            assert create_call_kwargs["model"] == "mistral-small-latest"
        finally:
            import os

            os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_create_batch() -> None:
    """Test creating a batch job with Mistral provider."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_upload_response = Mock()
        mock_upload_response.id = "uploaded-file-123"

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-789"
        mock_batch_job.input_files = ["uploaded-file-123"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="QUEUED")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 2
        mock_batch_job.completed_requests = 0
        mock_batch_job.succeeded_requests = 0
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = {"test": "batch"}
        mock_batch_job.output_file = None
        mock_batch_job.error_file = None
        mock_batch_job.started_at = None
        mock_batch_job.completed_at = None

        mocked_mistral.return_value.files.upload_async = AsyncMock(return_value=mock_upload_response)
        mocked_mistral.return_value.batch.jobs.create_async = AsyncMock(return_value=mock_batch_job)

        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"custom_id": "1", "body": {"model": "mistral-small-latest", "messages": []}}\n')
            tmp_path = f.name

        try:
            result = await provider._acreate_batch(
                input_file_path=tmp_path,
                endpoint="/v1/chat/completions",
                completion_window="24h",
                metadata={"test": "batch"},
            )

            assert result.id == "batch-789"
            assert result.status == "validating"
            assert result.input_file_id == "uploaded-file-123"

            mocked_mistral.return_value.files.upload_async.assert_called_once()
            mocked_mistral.return_value.batch.jobs.create_async.assert_called_once()

            # Verify model was extracted from JSONL
            create_call_kwargs = mocked_mistral.return_value.batch.jobs.create_async.call_args[1]
            assert create_call_kwargs["model"] == "mistral-small-latest"
        finally:
            import os

            os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_retrieve_batch() -> None:
    """Test retrieving a batch job with Mistral provider."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-retrieve-123"
        mock_batch_job.input_files = ["file-abc"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="RUNNING")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 10
        mock_batch_job.completed_requests = 5
        mock_batch_job.succeeded_requests = 5
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = None
        mock_batch_job.error_file = None
        mock_batch_job.started_at = 1700000100
        mock_batch_job.completed_at = None

        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=mock_batch_job)

        result = await provider._aretrieve_batch("batch-retrieve-123")

        assert result.id == "batch-retrieve-123"
        assert result.status == "in_progress"
        mocked_mistral.return_value.batch.jobs.get_async.assert_called_once_with(job_id="batch-retrieve-123")


@pytest.mark.asyncio
async def test_cancel_batch() -> None:
    """Test cancelling a batch job with Mistral provider."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-cancel-123"
        mock_batch_job.input_files = ["file-abc"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="CANCELLATION_REQUESTED")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 10
        mock_batch_job.completed_requests = 3
        mock_batch_job.succeeded_requests = 3
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = None
        mock_batch_job.error_file = None
        mock_batch_job.started_at = 1700000100
        mock_batch_job.completed_at = None

        mocked_mistral.return_value.batch.jobs.cancel_async = AsyncMock(return_value=mock_batch_job)

        result = await provider._acancel_batch("batch-cancel-123")

        assert result.id == "batch-cancel-123"
        assert result.status == "cancelling"
        mocked_mistral.return_value.batch.jobs.cancel_async.assert_called_once_with(job_id="batch-cancel-123")


@pytest.mark.asyncio
async def test_list_batches() -> None:
    """Test listing batch jobs with Mistral provider."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_job1 = Mock()
        mock_job1.id = "batch-list-1"
        mock_job1.input_files = ["file-1"]
        mock_job1.endpoint = "/v1/chat/completions"
        mock_job1.status = Mock(value="SUCCESS")
        mock_job1.created_at = 1700000000
        mock_job1.total_requests = 5
        mock_job1.completed_requests = 5
        mock_job1.succeeded_requests = 5
        mock_job1.failed_requests = 0
        mock_job1.errors = []
        mock_job1.metadata = None
        mock_job1.output_file = "output-1"
        mock_job1.error_file = None
        mock_job1.started_at = 1700000100
        mock_job1.completed_at = 1700000200

        mock_batch_jobs = Mock()
        mock_batch_jobs.data = [mock_job1]

        mocked_mistral.return_value.batch.jobs.list_async = AsyncMock(return_value=mock_batch_jobs)

        result = await provider._alist_batches(limit=10)

        assert len(result) == 1
        assert result[0].id == "batch-list-1"
        assert result[0].status == "completed"
        mocked_mistral.return_value.batch.jobs.list_async.assert_called_once_with(page=0, page_size=10)


@pytest.mark.asyncio
async def test_list_batches_after_param_raises_error() -> None:
    """Test that using 'after' parameter raises ValueError since Mistral uses page-based pagination."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral"):
        provider = MistralProvider(api_key="test-api-key")

        with pytest.raises(ValueError, match="Mistral batch API uses page-based pagination"):
            await provider._alist_batches(after="batch-123", limit=10)


@pytest.mark.asyncio
async def test_list_batches_with_page_kwarg() -> None:
    """Test that page kwarg is passed correctly for Mistral's page-based pagination."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_jobs = Mock()
        mock_batch_jobs.data = []

        mocked_mistral.return_value.batch.jobs.list_async = AsyncMock(return_value=mock_batch_jobs)

        await provider._alist_batches(limit=20, page=2)

        mocked_mistral.return_value.batch.jobs.list_async.assert_called_once_with(page=2, page_size=20)


@pytest.mark.asyncio
async def test_create_batch_mixed_models_raises_error() -> None:
    """Test that batch file with different models raises MixedModelError."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.providers.mistral.utils import MixedModelError

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_upload_response = Mock()
        mock_upload_response.id = "uploaded-file-123"
        mocked_mistral.return_value.files.upload_async = AsyncMock(return_value=mock_upload_response)

        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"custom_id": "1", "body": {"model": "mistral-small-latest", "messages": []}}\n')
            f.write('{"custom_id": "2", "body": {"model": "mistral-large-latest", "messages": []}}\n')
            tmp_path = f.name

        try:
            with pytest.raises(MixedModelError, match="requires all requests to use the same model"):
                await provider._acreate_batch(
                    input_file_path=tmp_path,
                    endpoint="/v1/chat/completions",
                )
        finally:
            import os

            os.unlink(tmp_path)


@pytest.mark.asyncio
async def test_create_batch_model_mismatch_raises_error() -> None:
    """Test that explicit model kwarg mismatching file content raises ValueError."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_upload_response = Mock()
        mock_upload_response.id = "uploaded-file-123"
        mocked_mistral.return_value.files.upload_async = AsyncMock(return_value=mock_upload_response)

        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"custom_id": "1", "body": {"model": "mistral-small-latest", "messages": []}}\n')
            tmp_path = f.name

        try:
            with pytest.raises(ValueError, match="Model mismatch"):
                await provider._acreate_batch(
                    input_file_path=tmp_path,
                    endpoint="/v1/chat/completions",
                    model="mistral-large-latest",
                )
        finally:
            import os

            os.unlink(tmp_path)


def test_create_mistral_completion_raises_when_choice_message_is_none() -> None:
    """Guard against the mistralai v2 `choice.message: AssistantMessage | None` type.

    A real chat completion always carries a message, but the SDK types permit None.
    The converter should fail loudly rather than silently emit a truncated ChatCompletion.
    """
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    choice = Mock()
    choice.message = None
    response = Mock()
    response.choices = [choice]

    with pytest.raises(ValueError, match="without a message"):
        _create_mistral_completion_from_response(response, model="mistral-small-latest")


def test_create_mistral_completion_builds_chatcompletion_from_well_formed_response() -> None:
    """Happy path for `_create_mistral_completion_from_response`.

    Covers the `message_data is not None` branch the guard introduced and exercises the
    rest of the converter against a well-formed response so the function has baseline
    unit coverage beyond the error path.
    """
    pytest.importorskip("mistralai")
    from mistralai.client.models import UsageInfo

    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    message = Mock()
    message.content = "Hello from Mistral!"
    message.tool_calls = None

    choice = Mock()
    choice.message = message
    choice.finish_reason = "stop"

    usage = UsageInfo(prompt_tokens=12, completion_tokens=7, total_tokens=19)

    response = Mock()
    response.id = "chatcmpl-abc"
    response.created = 1_700_000_000
    response.choices = [choice]
    response.usage = usage

    completion = _create_mistral_completion_from_response(response, model="mistral-small-latest")

    assert completion.id == "chatcmpl-abc"
    assert completion.model == "mistral-small-latest"
    assert completion.created == 1_700_000_000
    assert completion.object == "chat.completion"
    assert len(completion.choices) == 1
    assert completion.choices[0].index == 0
    assert completion.choices[0].finish_reason == "stop"
    assert completion.choices[0].message.role == "assistant"
    assert completion.choices[0].message.content == "Hello from Mistral!"
    assert completion.choices[0].message.tool_calls is None
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 12
    assert completion.usage.completion_tokens == 7
    assert completion.usage.total_tokens == 19


def test_create_mistral_completion_extracts_reasoning_and_signature() -> None:
    """A ThinkChunk's text lands on `reasoning` and its signature on `extra_content`."""
    pytest.importorskip("mistralai")
    from mistralai.client.models import TextChunk, ThinkChunk

    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    message = Mock()
    message.content = [
        ThinkChunk(thinking=[TextChunk(text="step one"), TextChunk(text="step two")], signature="sig-abc"),
        TextChunk(text="the answer"),
    ]
    message.tool_calls = None

    choice = Mock()
    choice.message = message
    choice.finish_reason = "stop"

    response = Mock()
    response.id = "chatcmpl-abc"
    response.created = 1_700_000_000
    response.choices = [choice]
    response.usage = None

    completion = _create_mistral_completion_from_response(response, model="mistral-medium-3-5")

    assert completion.choices[0].message.content == "the answer"
    assert completion.choices[0].message.reasoning is not None
    assert completion.choices[0].message.reasoning.content == "step one\nstep two"
    assert completion.choices[0].message.extra_content == {"mistral": {"signature": "sig-abc"}}


def test_create_mistral_completion_omits_extra_content_without_signature() -> None:
    """Mistral leaves the signature unset today, so extra_content stays absent."""
    pytest.importorskip("mistralai")
    from mistralai.client.models import TextChunk, ThinkChunk

    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    message = Mock()
    message.content = [ThinkChunk(thinking=[TextChunk(text="step one")]), TextChunk(text="the answer")]
    message.tool_calls = None

    choice = Mock()
    choice.message = message
    choice.finish_reason = "stop"

    response = Mock()
    response.id = "chatcmpl-abc"
    response.created = 1_700_000_000
    response.choices = [choice]
    response.usage = None

    completion = _create_mistral_completion_from_response(response, model="mistral-medium-3-5")

    assert completion.choices[0].message.reasoning is not None
    assert completion.choices[0].message.extra_content is None


def test_create_mistral_completion_strips_response_block_from_reasoning() -> None:
    """When Mistral leaks the answer into the thinking trace, reasoning keeps only the thinking.

    Some Mistral models return an empty content array and wrap the real answer in
    `<response>` tags inside the thinking block. The converter recovers the answer, and the
    reasoning it reports must not repeat that answer or the tags around it.
    """
    pytest.importorskip("mistralai")
    from mistralai.client.models import TextChunk, ThinkChunk

    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    message = Mock()
    message.content = [
        ThinkChunk(thinking=[TextChunk(text="Let me work it out.<response>The answer is 42.</response>")])
    ]
    message.tool_calls = None

    choice = Mock()
    choice.message = message
    choice.finish_reason = "stop"

    response = Mock()
    response.id = "chatcmpl-abc"
    response.created = 1_700_000_000
    response.choices = [choice]
    response.usage = None

    completion = _create_mistral_completion_from_response(response, model="magistral-medium-latest")

    assert completion.choices[0].message.content == "The answer is 42."
    assert completion.choices[0].message.reasoning is not None
    assert completion.choices[0].message.reasoning.content == "Let me work it out."


def test_create_mistral_completion_drops_reasoning_that_is_only_a_response_block() -> None:
    """A thinking trace that holds nothing but the answer leaves no reasoning behind."""
    pytest.importorskip("mistralai")
    from mistralai.client.models import TextChunk, ThinkChunk

    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    message = Mock()
    message.content = [ThinkChunk(thinking=[TextChunk(text="<response>The answer is 42.</response>")])]
    message.tool_calls = None

    choice = Mock()
    choice.message = message
    choice.finish_reason = "stop"

    response = Mock()
    response.id = "chatcmpl-abc"
    response.created = 1_700_000_000
    response.choices = [choice]
    response.usage = None

    completion = _create_mistral_completion_from_response(response, model="magistral-medium-latest")

    assert completion.choices[0].message.content == "The answer is 42."
    assert completion.choices[0].message.reasoning is None


def test_create_openai_chunk_captures_thinking_signature() -> None:
    """Streaming deltas surface the thinking signature the same way as non-streaming."""
    pytest.importorskip("mistralai")
    from mistralai.client.models import TextChunk, ThinkChunk

    from any_llm.providers.mistral.utils import _create_openai_chunk_from_mistral_chunk

    choice = Mock()
    choice.index = 0
    choice.delta.content = [ThinkChunk(thinking=[TextChunk(text="step one")], signature="sig-abc")]
    choice.delta.role = "assistant"
    choice.delta.tool_calls = None
    choice.finish_reason = None

    event = Mock()
    event.data.id = "chatcmpl-abc"
    event.data.created = 1_700_000_000
    event.data.model = "mistral-medium-3-5"
    event.data.choices = [choice]
    event.data.usage = None

    chunk = _create_openai_chunk_from_mistral_chunk(event)

    assert chunk.choices[0].delta.reasoning is not None
    assert chunk.choices[0].delta.reasoning.content == "step one"
    assert chunk.choices[0].delta.extra_content == {"mistral": {"signature": "sig-abc"}}


def test_create_openai_chunk_strips_response_block_from_reasoning() -> None:
    """Streaming must recover a <response>-wrapped answer the same way non-streaming does.

    #1302 fixed this for `_create_mistral_completion_from_response` but left the streaming
    converter untouched, so `stream=True` silently returned an empty `delta.content` for the
    same payload. This is the streaming half of that fix.
    """
    pytest.importorskip("mistralai")
    from mistralai.client.models import TextChunk, ThinkChunk

    from any_llm.providers.mistral.utils import _create_openai_chunk_from_mistral_chunk

    choice = Mock()
    choice.index = 0
    choice.delta.content = [
        ThinkChunk(thinking=[TextChunk(text="Let me work it out.<response>The answer is 42.</response>")])
    ]
    choice.delta.role = "assistant"
    choice.delta.tool_calls = None
    choice.finish_reason = None

    event = Mock()
    event.data.id = "chatcmpl-abc"
    event.data.created = 1_700_000_000
    event.data.model = "magistral-medium-latest"
    event.data.choices = [choice]
    event.data.usage = None

    chunk = _create_openai_chunk_from_mistral_chunk(event)

    assert chunk.choices[0].delta.content == "The answer is 42."
    assert chunk.choices[0].delta.reasoning is not None
    assert chunk.choices[0].delta.reasoning.content == "Let me work it out."


def test_create_openai_chunk_leaves_plain_reasoning_unchanged() -> None:
    """Regression: a normal streaming chunk with plain reasoning and no tags is unaffected."""
    pytest.importorskip("mistralai")
    from mistralai.client.models import TextChunk, ThinkChunk

    from any_llm.providers.mistral.utils import _create_openai_chunk_from_mistral_chunk

    choice = Mock()
    choice.index = 0
    choice.delta.content = [ThinkChunk(thinking=[TextChunk(text="just thinking, nothing special")])]
    choice.delta.role = "assistant"
    choice.delta.tool_calls = None
    choice.finish_reason = None

    event = Mock()
    event.data.id = "chatcmpl-abc"
    event.data.created = 1_700_000_000
    event.data.model = "mistral-medium-3-5"
    event.data.choices = [choice]
    event.data.usage = None

    chunk = _create_openai_chunk_from_mistral_chunk(event)

    assert chunk.choices[0].delta.content is None
    assert chunk.choices[0].delta.reasoning is not None
    assert chunk.choices[0].delta.reasoning.content == "just thinking, nothing special"


@pytest.mark.asyncio
async def test_timeout_is_translated_to_timeout_ms() -> None:
    """The seconds-based any-llm ``timeout`` must become the SDK's ``timeout_ms``.

    Binds the produced kwargs against the real ``complete_async`` signature so a
    forwarded-but-unsupported keyword fails here instead of at request time.
    """
    pytest.importorskip("mistralai")
    from mistralai.client.chat import Chat

    from any_llm.providers.mistral.mistral import MistralProvider

    converted = MistralProvider._convert_completion_params(
        CompletionParams(model_id="mistral-small-latest", messages=[{"role": "user", "content": "Hi"}]),
        timeout=600,
    )

    assert converted["timeout_ms"] == 600_000
    assert "timeout" not in converted
    signature(Chat.complete_async).bind_partial(Mock(), model="mistral-small-latest", **converted)


def test_seed_is_sent_as_random_seed() -> None:
    """Mistral calls the seed random_seed; a seed keyword makes complete_async raise TypeError."""
    pytest.importorskip("mistralai")
    from mistralai.client.chat import Chat

    from any_llm.providers.mistral.mistral import MistralProvider

    converted = MistralProvider._convert_completion_params(
        CompletionParams(model_id="mistral-small-latest", messages=[{"role": "user", "content": "Hi"}], seed=42)
    )

    assert converted["random_seed"] == 42
    assert "seed" not in converted
    signature(Chat.complete_async).bind_partial(Mock(), model="mistral-small-latest", **converted)
    signature(Chat.stream_async).bind_partial(Mock(), model="mistral-small-latest", **converted)


def test_timeout_absent_when_not_requested() -> None:
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    converted = MistralProvider._convert_completion_params(
        CompletionParams(model_id="mistral-small-latest", messages=[{"role": "user", "content": "Hi"}])
    )

    assert "timeout_ms" not in converted


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [("error", "error"), ("model_length", "length"), ("stop", "stop")],
)
def test_create_mistral_completion_maps_finish_reason(finish_reason: str, expected: str) -> None:
    """model_length becomes length; any other Mistral finish_reason reaches the caller as sent."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    message = Mock()
    message.content = "partial"
    message.tool_calls = None

    choice = Mock()
    choice.message = message
    choice.finish_reason = finish_reason

    response = Mock()
    response.id = "chatcmpl-abc"
    response.created = 1_700_000_000
    response.choices = [choice]
    response.usage = None

    completion = _create_mistral_completion_from_response(response, model="mistral-small-latest")

    assert completion.choices[0].finish_reason == expected
    assert completion.choices[0].message.content == "partial"


def test_create_openai_chunk_keeps_nonstandard_finish_reason() -> None:
    """Mistral's streaming ``error`` finish_reason reaches the caller as sent."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _create_openai_chunk_from_mistral_chunk

    choice = Mock()
    choice.index = 0
    choice.delta.content = "partial"
    choice.delta.role = "assistant"
    choice.delta.tool_calls = None
    choice.finish_reason = "error"

    event = Mock()
    event.data.id = "chatcmpl-abc"
    event.data.created = 1_700_000_000
    event.data.model = "mistral-small-latest"
    event.data.choices = [choice]
    event.data.usage = None

    chunk = _create_openai_chunk_from_mistral_chunk(event)

    assert chunk.choices[0].finish_reason == "error"


_MISTRAL_CACHED_USAGE = {
    "prompt_tokens": 13406,
    "completion_tokens": 2,
    "total_tokens": 13408,
    "prompt_tokens_details": {"cached_tokens": 13376},
    "completion_tokens_details": {"reasoning_tokens": 0},
}


def test_create_mistral_completion_keeps_cached_tokens() -> None:
    """Mistral sends prompt_tokens_details as an extra its UsageInfo model does not declare."""
    pytest.importorskip("mistralai")
    from mistralai.client.models import UsageInfo

    from any_llm.providers.mistral.utils import _create_mistral_completion_from_response

    response = Mock()
    response.id = "chatcmpl-abc"
    response.created = 1
    response.choices = []
    response.usage = UsageInfo.model_validate(_MISTRAL_CACHED_USAGE)

    completion = _create_mistral_completion_from_response(response, model="mistral-small-latest")

    assert completion.usage is not None
    assert completion.usage.prompt_tokens_details is not None
    assert completion.usage.prompt_tokens_details.cached_tokens == 13376
    assert completion.usage.completion_tokens_details is not None
    assert completion.usage.completion_tokens_details.reasoning_tokens == 0


def test_create_mistral_chunk_keeps_cached_tokens() -> None:
    pytest.importorskip("mistralai")
    from mistralai.client.models import UsageInfo

    from any_llm.providers.mistral.utils import _create_openai_chunk_from_mistral_chunk

    event = Mock()
    event.data.id = "chunk-1"
    event.data.created = 1
    event.data.model = "mistral-small-latest"
    event.data.choices = []
    event.data.usage = UsageInfo.model_validate(_MISTRAL_CACHED_USAGE)

    chunk = _create_openai_chunk_from_mistral_chunk(event)

    assert chunk.usage is not None
    assert chunk.usage.prompt_tokens == 13406
    assert chunk.usage.prompt_tokens_details is not None
    assert chunk.usage.prompt_tokens_details.cached_tokens == 13376


@pytest.mark.asyncio
async def test_acompletion_forwards_prompt_cache_key() -> None:
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    with (
        patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral,
        patch("any_llm.providers.mistral.mistral._create_mistral_completion_from_response"),
    ):
        provider = MistralProvider(api_key="test-api-key")
        mocked_mistral.return_value.chat.complete_async = AsyncMock(return_value=Mock())

        await provider.acompletion(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": "Hello"}],
            prompt_cache_key="tenant-1",
        )

        assert mocked_mistral.return_value.chat.complete_async.call_args[1]["prompt_cache_key"] == "tenant-1"


def _mock_speech_client(mocked_mistral: Mock, audio: bytes = b"RIFF-fake-wav") -> AsyncMock:
    response = Mock()
    response.audio_data = base64.b64encode(audio).decode()
    complete = AsyncMock(return_value=response)
    mocked_mistral.return_value.audio.speech.complete_async = complete
    return complete


@pytest.mark.asyncio
async def test_speech_sends_voice_as_voice_id_and_decodes_base64() -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral, audio=b"audio-bytes")
        provider = MistralProvider(api_key="test-api-key")

        result = await provider._aspeech(
            AudioSpeechParams(model_id="voxtral-mini-tts-2603", input="Hello", voice="en_paul_neutral")
        )

    assert result == b"audio-bytes"
    complete.assert_awaited_once_with(model="voxtral-mini-tts-2603", input="Hello", voice_id="en_paul_neutral")


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["pcm", "wav", "mp3", "flac", "opus"])
async def test_speech_forwards_supported_response_format(response_format: str) -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral)
        provider = MistralProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(
                model_id="voxtral-mini-tts-2603",
                input="Hello",
                voice="en_paul_neutral",
                response_format=response_format,  # type: ignore[arg-type]
            )
        )

    assert complete.call_args.kwargs["response_format"] == response_format


@pytest.mark.asyncio
async def test_speech_forwards_extra_kwargs_to_sdk() -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral)
        provider = MistralProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(model_id="voxtral-mini-tts-2603", input="Hello", voice="en_paul_neutral"),
            ref_audio="base64-clip",
        )

    assert complete.call_args.kwargs["ref_audio"] == "base64-clip"


@pytest.mark.asyncio
async def test_speech_translates_timeout_to_timeout_ms() -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral)
        provider = MistralProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(model_id="voxtral-mini-tts-2603", input="Hello", voice="en_paul_neutral"),
            timeout=2.5,
        )

    assert complete.call_args.kwargs["timeout_ms"] == 2500
    assert "timeout" not in complete.call_args.kwargs


@pytest.mark.asyncio
async def test_speech_rejects_aac() -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral)
        provider = MistralProvider(api_key="test-api-key")

        with pytest.raises(UnsupportedParameterError, match="response_format") as excinfo:
            await provider._aspeech(
                AudioSpeechParams(
                    model_id="voxtral-mini-tts-2603", input="Hello", voice="en_paul_neutral", response_format="aac"
                )
            )

    assert "aac" in str(excinfo.value)
    complete.assert_not_called()


@pytest.mark.asyncio
async def test_speech_rejects_stream() -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral)
        provider = MistralProvider(api_key="test-api-key")

        with pytest.raises(UnsupportedParameterError, match="stream"):
            await provider._aspeech(
                AudioSpeechParams(model_id="voxtral-mini-tts-2603", input="Hello", voice="en_paul_neutral"),
                stream=True,
            )

    complete.assert_not_called()


@pytest.mark.asyncio
async def test_speech_forwards_stream_false() -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral)
        provider = MistralProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(model_id="voxtral-mini-tts-2603", input="Hello", voice="en_paul_neutral"),
            stream=False,
        )

    assert complete.call_args.kwargs["stream"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "value"), [("instructions", "Speak slowly"), ("speed", 1.5)])
async def test_speech_rejects_instructions_and_speed(field: str, value: Any) -> None:
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        complete = _mock_speech_client(mocked_mistral)
        provider = MistralProvider(api_key="test-api-key")

        with pytest.raises(UnsupportedParameterError, match=field):
            await provider._aspeech(
                AudioSpeechParams(
                    model_id="voxtral-mini-tts-2603", input="Hello", voice="en_paul_neutral", **{field: value}
                )
            )

    complete.assert_not_called()


def test_completion_reports_the_mistral_service_tier() -> None:
    from mistralai.client.models import ChatCompletionResponse

    response = ChatCompletionResponse.model_validate(
        {
            "id": "chatcmpl-tier",
            "object": "chat.completion",
            "model": "mistral-small-latest",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
                "service_tier": "priority",
            },
        }
    )

    completion = _create_mistral_completion_from_response(response, model="mistral-small-latest")

    assert completion.service_tier == "priority"


def test_streaming_reports_the_mistral_service_tier() -> None:
    from mistralai.client.models import CompletionEvent

    event = CompletionEvent.model_validate(
        {
            "data": {
                "id": "chatcmpl-tier",
                "object": "chat.completion.chunk",
                "model": "mistral-small-latest",
                "created": 1,
                "choices": [],
                "usage": {
                    "prompt_tokens": 21,
                    "completion_tokens": 4,
                    "total_tokens": 25,
                    "service_tier": "priority",
                },
            }
        }
    )

    chunk = _create_openai_chunk_from_mistral_chunk(event)

    assert chunk.service_tier == "priority"


@pytest.mark.parametrize("usage_extra", [{}, {"service_tier": None}])
def test_service_tier_stays_none_when_mistral_omits_it(usage_extra: dict[str, Any]) -> None:
    from mistralai.client.models import ChatCompletionResponse

    response = ChatCompletionResponse.model_validate(
        {
            "id": "chatcmpl-tier",
            "object": "chat.completion",
            "model": "mistral-small-latest",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, **usage_extra},
        }
    )

    assert _create_mistral_completion_from_response(response, model="mistral-small-latest").service_tier is None


def test_streaming_service_tier_stays_none_when_mistral_omits_it() -> None:
    from mistralai.client.models import CompletionEvent

    event = CompletionEvent.model_validate(
        {
            "data": {
                "id": "chatcmpl-tier",
                "object": "chat.completion.chunk",
                "model": "mistral-small-latest",
                "created": 1,
                "choices": [],
                "usage": {"prompt_tokens": 21, "completion_tokens": 4, "total_tokens": 25},
            }
        }
    )

    assert _create_openai_chunk_from_mistral_chunk(event).service_tier is None


@pytest.mark.parametrize(
    ("usage", "expected"),
    [(SimpleNamespace(service_tier="flex"), "flex"), (SimpleNamespace(), None)],
)
def test_service_tier_from_a_usage_without_the_typed_field(usage: SimpleNamespace, expected: str | None) -> None:
    """Older mistralai releases keep `service_tier` as an untyped extra, or lack it entirely."""
    assert _service_tier_from_usage(cast("Any", usage)) == expected
