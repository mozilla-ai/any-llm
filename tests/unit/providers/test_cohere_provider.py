import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from cohere.types import Usage as CohereUsage
from cohere.types import UsageTokens
from cohere.v2.types import (
    ContentDeltaV2ChatStreamResponse,
    MessageEndV2ChatStreamResponse,
    ToolCallDeltaV2ChatStreamResponse,
    ToolCallEndV2ChatStreamResponse,
    ToolCallStartV2ChatStreamResponse,
    ToolPlanDeltaV2ChatStreamResponse,
    V2ChatResponse,
)
from pydantic import BaseModel

from any_llm import AnyLLM
from any_llm.exceptions import ProviderError, UnsupportedParameterError
from any_llm.providers.cohere.utils import (
    _convert_cohere_embedding_response,
    _convert_response,
    _create_openai_chunk_from_cohere_chunk,
    _patch_messages,
)
from any_llm.types.completion import CompletionParams, CreateEmbeddingResponse, ReasoningEffort
from any_llm.utils.streaming import accumulate_chunks


def _cohere_sse_client(*events: dict[str, object]) -> httpx.AsyncClient:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/chat"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _completed_cohere_stream() -> AsyncIterator[MessageEndV2ChatStreamResponse]:
    yield MessageEndV2ChatStreamResponse.model_validate({"delta": {"finish_reason": "COMPLETE"}})


def _mk_provider() -> Any:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    return CohereProvider(api_key="test-api-key")


def test_preprocess_response_format() -> None:
    provider = _mk_provider()

    class StructuredOutput(BaseModel):
        foo: str
        bar: int

    json_schema = {"type": "json_object", "schema": StructuredOutput.model_json_schema()}

    outp_basemodel = provider._preprocess_response_format(StructuredOutput)

    outp_dict = provider._preprocess_response_format(json_schema)

    assert isinstance(outp_basemodel, dict)
    assert isinstance(outp_dict, dict)

    assert outp_basemodel == outp_dict


@pytest.mark.asyncio
async def test_stream_with_response_format_passes_to_chat_stream() -> None:
    response_format = {"type": "json_object"}
    provider = _mk_provider()

    provider.client.chat_stream = Mock(return_value=_completed_cohere_stream())
    result = await provider._acompletion(
        CompletionParams(
            model_id="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
            response_format=response_format,
        )
    )
    collected = [chunk async for chunk in result]

    assert [chunk.choices[0].finish_reason for chunk in collected] == ["stop"]
    provider.client.chat_stream.assert_called_once_with(
        model="model-id",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=response_format,
    )


@pytest.mark.asyncio
async def test_streamed_chunks_carry_requested_model_id() -> None:
    provider = _mk_provider()

    async def _stream() -> Any:
        yield _mock_content_delta_chunk("Hello")
        yield _mock_content_delta_chunk(" there")
        yield _mock_message_end_chunk("COMPLETE")

    provider.client.chat_stream = Mock(return_value=_stream())
    result = await provider._acompletion(
        CompletionParams(
            model_id="command-r7b-12-2024",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
        )
    )
    collected = [chunk async for chunk in result]

    assert len(collected) == 3
    assert {chunk.model for chunk in collected} == {"command-r7b-12-2024"}


@pytest.mark.asyncio
async def test_cohere_incomplete_stream_yields_partial_text_then_raises() -> None:
    async with _cohere_sse_client(
        {"type": "message-start", "id": "reply-1", "delta": {"message": {"role": "assistant"}}},
        {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": "partial"}}}},
    ) as client:
        provider = AnyLLM.create("cohere", api_key="test-api-key", httpx_client=client)
        stream = await provider.acompletion(
            model="command-a-03-2025", messages=[{"role": "user", "content": "Hi"}], stream=True
        )

        await anext(stream)
        partial = await anext(stream)
        assert partial.choices[0].delta.content == "partial"
        assert partial.choices[0].finish_reason is None
        with pytest.raises(ProviderError, match="stream ended before Cohere sent message-end") as error:
            await anext(stream)
        assert error.value.provider_name == "cohere"


@pytest.mark.asyncio
async def test_cohere_parallel_tool_stream_finishes_at_message_end() -> None:
    events: list[dict[str, object]] = [
        {"type": "message-start", "id": "reply-1", "delta": {"message": {"role": "assistant"}}},
    ]
    for index, city in enumerate(("Paris", "Madrid")):
        tool_call = {"id": f"call-{index}", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
        arguments = {"function": {"arguments": json.dumps({"city": city})}}
        events.extend(
            [
                {"type": "tool-call-start", "index": index, "delta": {"message": {"tool_calls": tool_call}}},
                {"type": "tool-call-delta", "index": index, "delta": {"message": {"tool_calls": arguments}}},
                {"type": "tool-call-end", "index": index},
            ]
        )
    events.append(
        {
            "type": "message-end",
            "delta": {"finish_reason": "TOOL_CALL", "usage": {"tokens": {"input_tokens": 12, "output_tokens": 8}}},
        }
    )

    async with _cohere_sse_client(*events) as client:
        provider = AnyLLM.create("cohere", api_key="test-api-key", httpx_client=client)
        stream = await provider.acompletion(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": "How is the weather in Paris and Madrid?"}],
            stream=True,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
        )
        chunks = [chunk async for chunk in stream]

    assert [chunk.choices[0].finish_reason for chunk in chunks] == [None] * (len(chunks) - 1) + ["tool_calls"]
    completion = accumulate_chunks(chunks)
    tool_calls = completion.choices[0].message.tool_calls
    assert tool_calls is not None
    assert [tool_call.id for tool_call in tool_calls] == ["call-0", "call-1"]
    assert [json.loads(tool_call.function.arguments) for tool_call in tool_calls if tool_call.type == "function"] == [
        {"city": "Paris"},
        {"city": "Madrid"},
    ]
    assert completion.usage is not None
    assert completion.usage.total_tokens == 20


def test_convert_completion_chunk_response_without_model_reports_unknown() -> None:
    provider = _mk_provider()

    result = provider._convert_completion_chunk_response(_mock_content_delta_chunk("Hi"))

    assert result.model == "unknown"


@pytest.mark.asyncio
async def test_parallel_tool_calls_raises() -> None:
    provider = _mk_provider()

    with pytest.raises(UnsupportedParameterError):
        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                parallel_tool_calls=False,
            )
        )


@pytest.mark.asyncio
async def test_named_tool_choice_raises() -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        pytest.raises(UnsupportedParameterError, match="'tool_choice' is not supported for cohere"),
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Weather in Rome?"}],
                tools=[{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
                tool_choice={"type": "function", "function": {"name": "weather"}},
            )
        )

    mock_chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", ["required", "none"])
async def test_string_tool_choice_is_sent_to_chat(tool_choice: str) -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        patch("any_llm.providers.cohere.cohere._convert_response", return_value=Mock()),
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                tool_choice=tool_choice,
            )
        )

    assert mock_chat.call_args.kwargs["tool_choice"] == tool_choice


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [None, 1])
async def test_single_completion_n_is_not_sent_to_chat(n: int | None) -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        patch("any_llm.providers.cohere.cohere._convert_response", return_value=Mock()),
    ):
        await provider.acompletion(model="model-id", messages=[{"role": "user", "content": "Hello"}], n=n)

    assert "n" not in mock_chat.call_args.kwargs


@pytest.mark.asyncio
async def test_single_completion_n_is_not_sent_to_chat_stream() -> None:
    provider = _mk_provider()

    with patch.object(
        provider.client, "chat_stream", autospec=True, return_value=_completed_cohere_stream()
    ) as mock_chat_stream:
        result = await provider.acompletion(
            model="model-id", messages=[{"role": "user", "content": "Hello"}], n=1, stream=True
        )
        assert [chunk.choices[0].finish_reason async for chunk in result] == ["stop"]

    assert "n" not in mock_chat_stream.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [2, 0, -1])
async def test_n_other_than_one_raises(n: int) -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        pytest.raises(UnsupportedParameterError, match="'n' is not supported for cohere"),
    ):
        await provider.acompletion(model="model-id", messages=[{"role": "user", "content": "Hello"}], n=n)

    mock_chat.assert_not_called()


def test_patch_messages_removes_name_from_tool_messages() -> None:
    """Test that _patch_messages removes 'name' field from tool messages."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": "I'll check the weather for you.",
            "tool_calls": [{"id": "call_123", "function": {"name": "get_weather"}}],
        },
        {"role": "tool", "name": "get_weather", "content": "It's sunny", "tool_call_id": "call_123"},
        {"role": "assistant", "content": "The weather is sunny."},
    ]

    result = _patch_messages(messages)

    # Check that the tool message no longer has 'name' field
    tool_message = next(msg for msg in result if msg["role"] == "tool")
    assert "name" not in tool_message
    assert tool_message["content"] == "It's sunny"
    assert tool_message["tool_call_id"] == "call_123"

    # Check that other messages are unchanged
    user_message = next(msg for msg in result if msg["role"] == "user")
    assert user_message == {"role": "user", "content": "What's the weather?"}


def test_patch_messages_converts_assistant_content_to_tool_plan() -> None:
    """Test that _patch_messages converts assistant content to tool_plan when tool_calls present."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Calculate 2+2"},
        {
            "role": "assistant",
            "content": "I'll calculate that for you.",
            "tool_calls": [{"id": "call_456", "function": {"name": "calculator"}}],
        },
        {"role": "tool", "content": "4", "tool_call_id": "call_456"},
    ]

    result = _patch_messages(messages)

    # Check that assistant message with tool_calls has content moved to tool_plan
    assistant_message = next(msg for msg in result if msg["role"] == "assistant" and msg.get("tool_calls"))
    assert "content" not in assistant_message
    assert assistant_message["tool_plan"] == "I'll calculate that for you."
    assert assistant_message["tool_calls"] == [{"id": "call_456", "function": {"name": "calculator"}}]


def test_patch_messages_leaves_regular_assistant_messages_unchanged() -> None:
    """Test that _patch_messages doesn't modify assistant messages without tool_calls."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hello! How can I help you?"},
        {"role": "user", "content": "Thanks"},
    ]

    result = _patch_messages(messages)

    # Messages should be unchanged
    assert result == messages

    # Verify assistant message still has content
    assistant_message = next(msg for msg in result if msg["role"] == "assistant")
    assert assistant_message["content"] == "Hello! How can I help you?"
    assert "tool_plan" not in assistant_message


def test_patch_messages_with_invalid_tool_sequence_raises_error() -> None:
    """Test that an invalid tool message sequence raises a ValueError."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What's the weather?"},
        {"role": "tool", "name": "get_weather", "content": "It's sunny", "tool_call_id": "call_123"},
    ]
    with pytest.raises(ValueError, match=r"A tool message must be preceded by an assistant message with tool_calls."):
        _patch_messages(messages)


def test_patch_messages_with_parallel_tool_messages() -> None:
    """Test that multiple consecutive tool messages after an assistant message are valid."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Get weather for Paris and London."},
        {
            "role": "assistant",
            "content": "I'll check both cities.",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "get_weather", "arguments": '{"location":"Paris"}'}},
                {"id": "call_2", "function": {"name": "get_weather", "arguments": '{"location":"London"}'}},
            ],
        },
        {"role": "tool", "name": "get_weather", "content": "Sunny in Paris", "tool_call_id": "call_1"},
        {"role": "tool", "name": "get_weather", "content": "Rainy in London", "tool_call_id": "call_2"},
    ]

    result = _patch_messages(messages)

    tool_messages = [msg for msg in result if msg["role"] == "tool"]
    assert len(tool_messages) == 2
    for msg in tool_messages:
        assert "name" not in msg


def test_patch_messages_tool_after_tool_without_assistant_raises() -> None:
    """Test that a tool message group not preceded by an assistant message raises."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hello"},
        {"role": "tool", "content": "result1", "tool_call_id": "call_1"},
        {"role": "tool", "content": "result2", "tool_call_id": "call_2"},
    ]
    with pytest.raises(ValueError, match=r"A tool message must be preceded by an assistant message with tool_calls."):
        _patch_messages(messages)


_WEATHER_TOOL_CALLS: list[dict[str, Any]] = [
    {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Rome"}'}}
]


def _weather_history(assistant_message: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Weather in Rome?"},
        assistant_message,
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny 32C"},
    ]


def test_patch_messages_assistant_tool_calls_without_content_key() -> None:
    """An assistant message with tool_calls and no content key (as Haystack sends it) gets no tool_plan."""
    result = _patch_messages(_weather_history({"role": "assistant", "tool_calls": _WEATHER_TOOL_CALLS}))

    assert result[1] == {"role": "assistant", "tool_calls": _WEATHER_TOOL_CALLS}


@pytest.mark.parametrize("content", [None, "", []])
def test_patch_messages_assistant_tool_calls_with_empty_content_omits_tool_plan(content: Any) -> None:
    """Null or empty content is dropped rather than sent to Cohere as a null or empty tool_plan."""
    result = _patch_messages(
        _weather_history({"role": "assistant", "content": content, "tool_calls": _WEATHER_TOOL_CALLS})
    )

    assert result[1] == {"role": "assistant", "tool_calls": _WEATHER_TOOL_CALLS}


def test_patch_messages_assistant_tool_calls_with_text_content_parts() -> None:
    """Text content parts are joined into a string tool_plan; non-text parts are dropped."""
    content = [
        {"type": "text", "text": "Checking "},
        {"type": "refusal", "refusal": "n/a"},
        {"type": "text", "text": "the weather."},
    ]
    result = _patch_messages(
        _weather_history({"role": "assistant", "content": content, "tool_calls": _WEATHER_TOOL_CALLS})
    )

    assert result[1] == {"role": "assistant", "tool_plan": "Checking the weather.", "tool_calls": _WEATHER_TOOL_CALLS}


@pytest.mark.parametrize(
    "malformed_part",
    [{"type": "text"}, {"type": "text", "text": None}, {"type": "text", "text": 42}],
    ids=["missing-text", "null-text", "non-string-text"],
)
def test_patch_messages_assistant_tool_calls_skips_malformed_text_parts(malformed_part: dict[str, Any]) -> None:
    """A text part without a string `text` is skipped instead of raising."""
    content = [malformed_part, {"type": "text", "text": "Checking the weather."}]
    result = _patch_messages(
        _weather_history({"role": "assistant", "content": content, "tool_calls": _WEATHER_TOOL_CALLS})
    )

    assert result[1] == {"role": "assistant", "tool_plan": "Checking the weather.", "tool_calls": _WEATHER_TOOL_CALLS}


def test_patch_messages_assistant_tool_calls_with_only_malformed_text_parts_omits_tool_plan() -> None:
    """When no text part carries a string, tool_plan is omitted."""
    result = _patch_messages(
        _weather_history({"role": "assistant", "content": [{"type": "text"}], "tool_calls": _WEATHER_TOOL_CALLS})
    )

    assert result[1] == {"role": "assistant", "tool_calls": _WEATHER_TOOL_CALLS}


def test_patch_messages_assistant_tool_calls_with_content_does_not_mutate_input() -> None:
    """The caller's message keeps its content; only the patched copy carries tool_plan."""
    assistant_message = {"role": "assistant", "content": "Let me check.", "tool_calls": _WEATHER_TOOL_CALLS}

    result = _patch_messages(_weather_history(assistant_message))

    assert result[1] == {"role": "assistant", "tool_plan": "Let me check.", "tool_calls": _WEATHER_TOOL_CALLS}
    assert assistant_message["content"] == "Let me check."


@pytest.mark.asyncio
async def test_completion_with_assistant_tool_calls_without_content() -> None:
    """End-to-end: a second agent turn whose assistant message has no content reaches the Cohere client."""
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    provider = CohereProvider(api_key="test-api-key")
    with (
        patch.object(provider.client, "chat", new_callable=AsyncMock) as mock_chat,
        patch.object(provider, "_convert_completion_response", return_value=Mock()),
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="command-r7b-12-2024",
                messages=_weather_history({"role": "assistant", "tool_calls": _WEATHER_TOOL_CALLS}),
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ],
            )
        )

    sent_messages = mock_chat.call_args.kwargs["messages"]
    assert sent_messages[1] == {"role": "assistant", "tool_calls": _WEATHER_TOOL_CALLS}


def test_preprocess_response_format_dataclass() -> None:
    from dataclasses import dataclass

    provider = _mk_provider()

    @dataclass
    class StructuredOutputDC:
        foo: str
        bar: int

    result = provider._preprocess_response_format(StructuredOutputDC)

    assert isinstance(result, dict)
    assert result["type"] == "json_object"
    assert "properties" in result["schema"]
    assert "foo" in result["schema"]["properties"]
    assert "bar" in result["schema"]["properties"]


def test_preprocess_response_format_unsupported_raises() -> None:
    provider = _mk_provider()

    with pytest.raises(ValueError, match="Unsupported response_format"):
        provider._preprocess_response_format("invalid")


_CITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
    "additionalProperties": False,
}


def test_preprocess_response_format_unwraps_openai_json_schema() -> None:
    provider = _mk_provider()

    result = provider._preprocess_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "City", "description": "A city", "strict": True, "schema": _CITY_SCHEMA},
        }
    )

    assert result == {"type": "json_object", "schema": _CITY_SCHEMA}


@pytest.mark.parametrize("json_schema", [None, "City", {"name": "City"}, {"name": "City", "schema": "not-a-dict"}])
def test_preprocess_response_format_json_schema_without_schema_raises(json_schema: Any) -> None:
    provider = _mk_provider()

    with pytest.raises(ValueError, match=r"json_schema\.schema"):
        provider._preprocess_response_format({"type": "json_schema", "json_schema": json_schema})


@pytest.mark.parametrize(
    "response_format",
    [{"type": "json_object"}, {"type": "text"}, {"type": "json_object", "schema": _CITY_SCHEMA}],
)
def test_preprocess_response_format_passes_cohere_shapes_through(response_format: dict[str, Any]) -> None:
    provider = _mk_provider()

    assert provider._preprocess_response_format(response_format) == response_format


@pytest.mark.asyncio
async def test_openai_json_schema_response_format_reaches_chat_as_json_object() -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        patch("any_llm.providers.cohere.cohere._convert_response", return_value=Mock()),
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Name a city"}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "City", "strict": True, "schema": _CITY_SCHEMA},
                },
            )
        )

    assert mock_chat.call_args.kwargs["response_format"] == {"type": "json_object", "schema": _CITY_SCHEMA}


def _function_tool(name: str, strict: bool | None = None) -> dict[str, Any]:
    function: dict[str, Any] = {"name": name, "description": f"{name} tool", "parameters": _CITY_SCHEMA}
    if strict is not None:
        function["strict"] = strict
    return {"type": "function", "function": function}


@pytest.mark.parametrize(
    ("strict_flags", "expected_strict_tools"),
    [
        ([True], True),
        ([True, True], True),
        ([False, None], False),
        ([False], False),
        ([None], False),
    ],
)
def test_convert_tools_strips_strict_and_reports_all_strict(
    strict_flags: list[bool | None], expected_strict_tools: bool
) -> None:
    provider = _mk_provider()
    tools = [_function_tool(f"tool_{i}", strict) for i, strict in enumerate(strict_flags)]

    converted, strict_tools = provider._convert_tools(tools)

    assert strict_tools is expected_strict_tools
    assert converted == [_function_tool(f"tool_{i}") for i in range(len(strict_flags))]
    assert tools[0]["function"].get("strict") == strict_flags[0]


@pytest.mark.parametrize("strict_flags", [[True, False], [True, None], [None, True]])
def test_convert_tools_rejects_mixed_strictness(strict_flags: list[bool | None]) -> None:
    provider = _mk_provider()
    tools = [_function_tool(f"tool_{i}", strict) for i, strict in enumerate(strict_flags)]

    with pytest.raises(UnsupportedParameterError, match="all be strict or all non-strict"):
        provider._convert_tools(tools)


def test_convert_tools_leaves_non_function_tools_alone() -> None:
    provider = _mk_provider()
    other_tool = {"type": "other", "name": "x"}

    converted, strict_tools = provider._convert_tools([other_tool])

    assert converted == [other_tool]
    assert strict_tools is False


@pytest.mark.asyncio
async def test_strict_tools_sent_when_every_tool_is_strict() -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        patch("any_llm.providers.cohere.cohere._convert_response", return_value=Mock()),
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Weather?"}],
                tools=[_function_tool("get_city", strict=True)],
            )
        )

    assert mock_chat.call_args.kwargs["tools"] == [_function_tool("get_city")]
    assert mock_chat.call_args.kwargs["strict_tools"] is True


@pytest.mark.asyncio
async def test_strict_tools_not_sent_for_non_strict_tools() -> None:
    provider = _mk_provider()

    with patch.object(
        provider.client, "chat_stream", autospec=True, return_value=_completed_cohere_stream()
    ) as mock_chat_stream:
        result = await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Weather?"}],
                tools=[_function_tool("get_city", strict=False)],
                stream=True,
            )
        )
        assert [chunk.choices[0].finish_reason async for chunk in result] == ["stop"]

    assert mock_chat_stream.call_args.kwargs["tools"] == [_function_tool("get_city")]
    assert "strict_tools" not in mock_chat_stream.call_args.kwargs


@pytest.mark.asyncio
async def test_explicit_strict_tools_kwarg_wins() -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        patch("any_llm.providers.cohere.cohere._convert_response", return_value=Mock()),
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Weather?"}],
                tools=[_function_tool("get_city", strict=True)],
            ),
            strict_tools=False,
        )

    assert mock_chat.call_args.kwargs["strict_tools"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning_effort", "expected_thinking"),
    [
        ("auto", None),
        ("none", {"type": "disabled"}),
        (None, {"type": "disabled"}),
        ("minimal", {"type": "enabled", "token_budget": 256}),
        ("low", {"type": "enabled", "token_budget": 1024}),
        ("medium", {"type": "enabled", "token_budget": 8192}),
        ("high", {"type": "enabled", "token_budget": 24576}),
        ("xhigh", {"type": "enabled", "token_budget": 32768}),
        ("max", {"type": "enabled", "token_budget": 32768}),
    ],
)
async def test_reasoning_effort_mapped_to_thinking(
    reasoning_effort: ReasoningEffort | None, expected_thinking: dict[str, Any] | None
) -> None:
    """Test reasoning_effort maps to Cohere thinking config like Gemini."""
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.chat = AsyncMock(return_value=Mock())

        with patch("any_llm.providers.cohere.cohere._convert_response", return_value=Mock()):
            provider = CohereProvider(api_key="test-api-key")
            await provider._acompletion(
                CompletionParams(
                    model_id="command-r-plus",
                    messages=[{"role": "user", "content": "Hello"}],
                    reasoning_effort=reasoning_effort,
                ),
            )

            call_kwargs = mock_client.chat.call_args[1]
            assert "reasoning_effort" not in call_kwargs
            if expected_thinking is None:
                assert "thinking" not in call_kwargs
            else:
                assert call_kwargs["thinking"] == expected_thinking


_THINKING_UNSUPPORTED_BODY = {
    "message": "invalid request: `thinking` parameter is not supported with the specified model."
}


@pytest.mark.asyncio
async def test_unsupported_thinking_is_reported_as_reasoning_effort() -> None:
    from cohere import BadRequestError

    provider = _mk_provider()
    error = BadRequestError(body=_THINKING_UNSUPPORTED_BODY)

    with (
        patch.object(provider.client, "chat", autospec=True, side_effect=error),
        pytest.raises(UnsupportedParameterError, match="'reasoning_effort' is not supported for cohere") as exc_info,
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="command-r7b-12-2024",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="minimal",
            )
        )

    assert exc_info.value.__cause__ is error


@pytest.mark.asyncio
async def test_unsupported_thinking_is_reported_as_reasoning_effort_when_streaming() -> None:
    from cohere import BadRequestError

    provider = _mk_provider()

    async def _stream() -> Any:
        raise BadRequestError(body=_THINKING_UNSUPPORTED_BODY)
        yield None

    with patch.object(provider.client, "chat_stream", autospec=True, return_value=_stream()):
        result = await provider._acompletion(
            CompletionParams(
                model_id="command-r7b-12-2024",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="minimal",
                stream=True,
            )
        )
        with pytest.raises(UnsupportedParameterError, match="'reasoning_effort' is not supported for cohere"):
            [chunk async for chunk in result]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "reasoning_effort", "kwargs"),
    [
        ({"message": "invalid request: something else is wrong."}, "minimal", {}),
        ({"message": "invalid request: tools are not supported while thinking is enabled."}, "minimal", {}),
        (_THINKING_UNSUPPORTED_BODY, "auto", {"thinking": {"type": "enabled", "token_budget": 256}}),
        (_THINKING_UNSUPPORTED_BODY, "minimal", {"thinking": {"type": "enabled", "token_budget": 256}}),
    ],
)
async def test_other_bad_requests_are_not_reported_as_reasoning_effort(
    body: dict[str, Any], reasoning_effort: ReasoningEffort, kwargs: dict[str, Any]
) -> None:
    from cohere import BadRequestError

    provider = _mk_provider()
    error = BadRequestError(body=body)

    with (
        patch.object(provider.client, "chat", autospec=True, side_effect=error),
        pytest.raises(BadRequestError) as exc_info,
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="command-r7b-12-2024",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,
            ),
            **kwargs,
        )

    assert exc_info.value is error


def _mock_tool_call(tool_id: str, name: str, arguments: str) -> Mock:
    """Create a mock Cohere ToolCallV2."""
    tc = Mock()
    tc.id = tool_id
    tc.function = Mock()
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


def _mock_v2chat_response(tool_calls: list[Mock], tool_plan: str = "I'll help.") -> Mock:
    """Create a mock V2ChatResponse with multiple tool calls."""
    response = Mock()
    response.finish_reason = "TOOL_CALL"
    response.id = "resp-123"
    response.created = 0
    response.message = Mock()
    response.message.tool_calls = tool_calls
    response.message.tool_plan = tool_plan
    response.message.content = None
    response.usage = CohereUsage(tokens=UsageTokens(input_tokens=10, output_tokens=20))
    return response


def test_convert_response_multiple_tool_calls() -> None:
    """Non-streaming: all tool calls are converted, not just the first."""
    tc1 = _mock_tool_call("call_1", "get_weather", '{"city":"NYC"}')
    tc2 = _mock_tool_call("call_2", "get_time", '{"tz":"EST"}')
    tc3 = _mock_tool_call("call_3", "get_news", '{"topic":"tech"}')

    result = _convert_response(_mock_v2chat_response([tc1, tc2, tc3]), model="command-r-plus")

    assert len(result.choices) == 1
    assert result.choices[0].finish_reason == "tool_calls"
    tool_calls = result.choices[0].message.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 3
    assert tool_calls[0].id == "call_1"
    assert tool_calls[0].function.name == "get_weather"  # type: ignore[union-attr]
    assert tool_calls[0].function.arguments == '{"city":"NYC"}'  # type: ignore[union-attr]
    assert tool_calls[1].id == "call_2"
    assert tool_calls[1].function.name == "get_time"  # type: ignore[union-attr]
    assert tool_calls[2].id == "call_3"
    assert tool_calls[2].function.name == "get_news"  # type: ignore[union-attr]


def test_convert_response_single_tool_call() -> None:
    """Non-streaming: single tool call still works correctly."""
    tc = _mock_tool_call("call_1", "get_weather", '{"city":"NYC"}')

    result = _convert_response(_mock_v2chat_response([tc]), model="command-r-plus")

    assert len(result.choices[0].message.tool_calls) == 1  # type: ignore[arg-type]
    assert result.choices[0].message.tool_calls[0].id == "call_1"  # type: ignore[index]


_WEATHER_CALL: dict[str, Any] = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


def _tool_call_response(**message: Any) -> V2ChatResponse:
    return V2ChatResponse.model_validate(
        {
            "id": "resp-123",
            "finish_reason": "TOOL_CALL",
            "message": {"role": "assistant", "tool_calls": [_WEATHER_CALL], **message},
        }
    )


def test_convert_response_tool_call_keeps_thinking_like_the_stream() -> None:
    """The reasoning before a tool call is returned the same way with and without streaming."""
    response = _tool_call_response(
        content=[{"type": "thinking", "thinking": "I need the weather."}], tool_plan="Let me check."
    )
    events = [
        ContentDeltaV2ChatStreamResponse.model_validate(
            {"index": 0, "delta": {"message": {"content": {"thinking": "I need the weather."}}}}
        ),
        ToolPlanDeltaV2ChatStreamResponse.model_validate({"delta": {"message": {"tool_plan": "Let me check."}}}),
        ToolCallStartV2ChatStreamResponse.model_validate(
            {"index": 0, "delta": {"message": {"tool_calls": _WEATHER_CALL}}}
        ),
        ToolCallDeltaV2ChatStreamResponse.model_validate(
            {"index": 0, "delta": {"message": {"tool_calls": {"function": {"arguments": '{"city": "Paris"}'}}}}}
        ),
        MessageEndV2ChatStreamResponse.model_validate({"delta": {"finish_reason": "TOOL_CALL"}}),
    ]

    message = _convert_response(response, model="command-a-reasoning-08-2025").choices[0].message
    streamed = accumulate_chunks(
        _create_openai_chunk_from_cohere_chunk(event, "command-a-reasoning-08-2025") for event in events
    )

    assert message.reasoning is not None
    assert message.reasoning.content == "I need the weather."
    assert message.model_dump() == streamed.choices[0].message.model_dump()


@pytest.mark.parametrize(
    ("message", "expected_content"),
    [
        ({"content": [{"type": "text", "text": "Checking."}]}, "Checking."),
        ({"tool_plan": "Plan. ", "content": [{"type": "text", "text": "Checking."}]}, "Plan. Checking."),
        ({}, None),
    ],
)
def test_convert_response_tool_call_keeps_text(message: dict[str, Any], expected_content: str | None) -> None:
    result = _convert_response(_tool_call_response(**message), model="command-a-03-2025")

    assert result.choices[0].message.content == expected_content
    assert result.choices[0].message.reasoning is None


def test_convert_response_joins_thinking_blocks() -> None:
    response = V2ChatResponse.model_validate(
        {
            "id": "resp-123",
            "finish_reason": "COMPLETE",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "First. "},
                    {"type": "thinking", "thinking": "Second."},
                    {"type": "text", "text": "Done."},
                ],
            },
        }
    )

    message = _convert_response(response, model="command-a-reasoning-08-2025").choices[0].message

    assert message.reasoning is not None
    assert message.reasoning.content == "First. Second."
    assert message.content == "Done."


def test_streaming_tool_call_start_uses_chunk_index() -> None:
    """Streaming: tool-call-start uses chunk.index, not hardcoded 0."""
    chunk = Mock()
    chunk.type = "tool-call-start"
    chunk.index = 2
    chunk.delta = Mock()
    chunk.delta.message = Mock()
    chunk.delta.message.tool_calls = Mock()
    chunk.delta.message.tool_calls.id = "call_abc"
    chunk.delta.message.tool_calls.function = Mock()
    chunk.delta.message.tool_calls.function.name = "get_weather"

    result = _create_openai_chunk_from_cohere_chunk(chunk, "command-a-03-2025")

    tool_calls = result.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].index == 2
    assert tool_calls[0].id == "call_abc"
    assert tool_calls[0].function.name == "get_weather"  # type: ignore[union-attr]


def test_streaming_tool_call_delta_uses_chunk_index() -> None:
    """Streaming: tool-call-delta uses chunk.index, not hardcoded 0."""
    chunk = Mock()
    chunk.type = "tool-call-delta"
    chunk.index = 3
    chunk.delta = Mock()
    chunk.delta.message = Mock()
    chunk.delta.message.tool_calls = Mock()
    chunk.delta.message.tool_calls.function = Mock()
    chunk.delta.message.tool_calls.function.arguments = '{"partial'

    result = _create_openai_chunk_from_cohere_chunk(chunk, "command-a-03-2025")

    tool_calls = result.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].index == 3
    assert tool_calls[0].function.arguments == '{"partial'  # type: ignore[union-attr]


def _mock_v2chat_text_response(finish_reason: Any, text: str = "Hello there") -> Mock:
    """Create a mock V2ChatResponse carrying a plain text turn."""
    response = Mock()
    response.finish_reason = finish_reason
    response.id = "resp-456"
    response.created = 0
    response.message = Mock()
    response.message.tool_calls = None
    response.message.tool_plan = None
    text_block = Mock()
    text_block.type = "text"
    text_block.text = text
    response.message.content = [text_block]
    response.usage = CohereUsage(tokens=UsageTokens(input_tokens=10, output_tokens=20))
    return response


def test_convert_response_maps_max_tokens_to_length() -> None:
    """A truncated Cohere turn must be reported as `length`, not `stop`."""
    result = _convert_response(_mock_v2chat_text_response("MAX_TOKENS"), model="command-a-03-2025")

    assert result.choices[0].finish_reason == "length"


@pytest.mark.parametrize("cohere_finish_reason", ["COMPLETE", "STOP_SEQUENCE"])
def test_convert_response_maps_natural_endings_to_stop(cohere_finish_reason: str) -> None:
    result = _convert_response(_mock_v2chat_text_response(cohere_finish_reason), model="command-a-03-2025")

    assert result.choices[0].finish_reason == "stop"


@pytest.mark.parametrize("cohere_finish_reason", ["ERROR", "TIMEOUT", "SOMETHING_NEW", None])
def test_convert_response_maps_unmappable_finish_reasons_to_stop(cohere_finish_reason: str | None) -> None:
    """Cohere reasons without an OpenAI equivalent fall back to `stop` rather than failing validation."""
    result = _convert_response(_mock_v2chat_text_response(cohere_finish_reason), model="command-a-03-2025")

    assert result.choices[0].finish_reason == "stop"


def test_convert_response_tool_call_without_tool_calls_reports_stop() -> None:
    """Claiming `tool_calls` on a message that carries none would break tool-calling consumers."""
    result = _convert_response(_mock_v2chat_text_response("TOOL_CALL"), model="command-a-03-2025")

    assert result.choices[0].message.tool_calls is None
    assert result.choices[0].finish_reason == "stop"


def _mock_content_delta_chunk(text: str) -> Mock:
    chunk = Mock()
    chunk.type = "content-delta"
    chunk.delta = Mock()
    chunk.delta.message = Mock()
    chunk.delta.message.content = Mock()
    chunk.delta.message.content.text = text
    return chunk


def _mock_message_end_chunk(finish_reason: Any) -> Mock:
    chunk = Mock()
    chunk.type = "message-end"
    chunk.delta = Mock()
    chunk.delta.finish_reason = finish_reason
    chunk.delta.usage = None
    return chunk


def test_streaming_message_end_maps_max_tokens_to_length() -> None:
    """Streaming: the terminal chunk must surface truncation instead of a plain stop."""
    result = _create_openai_chunk_from_cohere_chunk(_mock_message_end_chunk("MAX_TOKENS"), "command-a-03-2025")

    assert result.choices[0].finish_reason == "length"


def test_streaming_message_end_maps_tool_call_to_tool_calls() -> None:
    result = _create_openai_chunk_from_cohere_chunk(_mock_message_end_chunk("TOOL_CALL"), "command-a-03-2025")

    assert result.choices[0].finish_reason == "tool_calls"


def test_streaming_message_end_without_delta_falls_back_to_stop() -> None:
    chunk = Mock()
    chunk.type = "message-end"
    chunk.delta = None

    result = _create_openai_chunk_from_cohere_chunk(chunk, "command-a-03-2025")

    assert result.choices[0].finish_reason == "stop"


def test_streaming_message_end_still_reports_usage() -> None:
    chunk = _mock_message_end_chunk("COMPLETE")
    chunk.delta.usage = CohereUsage(tokens=UsageTokens(input_tokens=12, output_tokens=8))

    result = _create_openai_chunk_from_cohere_chunk(chunk, "command-a-03-2025")

    assert result.choices[0].finish_reason == "stop"
    assert result.usage is not None
    assert result.usage.prompt_tokens == 12
    assert result.usage.completion_tokens == 8
    assert result.usage.total_tokens == 20


def test_streaming_tool_call_index_defaults_to_zero_when_none() -> None:
    """Streaming: falls back to index 0 when chunk.index is None."""
    chunk = Mock()
    chunk.type = "tool-call-start"
    chunk.index = None
    chunk.delta = Mock()
    chunk.delta.message = Mock()
    chunk.delta.message.tool_calls = Mock()
    chunk.delta.message.tool_calls.id = "call_xyz"
    chunk.delta.message.tool_calls.function = Mock()
    chunk.delta.message.tool_calls.function.name = "search"

    result = _create_openai_chunk_from_cohere_chunk(chunk, "command-a-03-2025")

    assert result.choices[0].delta.tool_calls[0].index == 0  # type: ignore[index]


def _mock_embed_by_type_response(
    vectors: list[list[float]] | None = None,
    *,
    int8_vectors: list[list[int]] | None = None,
    input_tokens: int = 10,
    response_id: str = "emb-123",
) -> Mock:
    """Create a mock Cohere EmbedByTypeResponse."""
    response = Mock()
    response.id = response_id
    response.embeddings = Mock(spec=[])
    response.embeddings.float_ = vectors
    response.embeddings.int8 = int8_vectors
    response.embeddings.uint8 = None
    response.embeddings.binary = None
    response.embeddings.ubinary = None
    response.meta = Mock()
    response.meta.tokens = Mock()
    response.meta.tokens.input_tokens = input_tokens
    return response


def test_convert_cohere_embedding_response_single_vector() -> None:
    vectors = [[0.1, 0.2, 0.3]]
    mock_response = _mock_embed_by_type_response(vectors, input_tokens=5)

    result = _convert_cohere_embedding_response("embed-v4.0", mock_response)

    assert isinstance(result, CreateEmbeddingResponse)
    assert result.model == "embed-v4.0"
    assert len(result.data) == 1
    assert result.data[0].embedding == [0.1, 0.2, 0.3]
    assert result.data[0].index == 0
    assert result.data[0].object == "embedding"
    assert result.usage.prompt_tokens == 5
    assert result.usage.total_tokens == 5
    assert result.object == "list"


def test_convert_cohere_embedding_response_multiple_vectors() -> None:
    vectors = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    mock_response = _mock_embed_by_type_response(vectors, input_tokens=15)

    result = _convert_cohere_embedding_response("embed-v4.0", mock_response)

    assert result.model == "embed-v4.0"
    assert len(result.data) == 3
    for i, embedding in enumerate(result.data):
        assert embedding.index == i
        assert embedding.embedding == vectors[i]
    assert result.usage.prompt_tokens == 15


def test_convert_cohere_embedding_response_no_meta() -> None:
    vectors = [[0.1, 0.2]]
    mock_response = _mock_embed_by_type_response(vectors)
    mock_response.meta = None

    result = _convert_cohere_embedding_response("embed-v4.0", mock_response)

    assert result.model == "embed-v4.0"
    assert result.usage.prompt_tokens == 0
    assert result.usage.total_tokens == 0
    assert len(result.data) == 1


def test_convert_cohere_embedding_response_uses_billed_units_when_tokens_absent() -> None:
    """embed-v4.0 reports usage under meta.billed_units; meta.tokens is null, so fall back to it."""
    vectors = [[0.1, 0.2, 0.3]]
    mock_response = _mock_embed_by_type_response(vectors)
    mock_response.meta.tokens = None
    mock_response.meta.billed_units = Mock()
    mock_response.meta.billed_units.input_tokens = 7

    result = _convert_cohere_embedding_response("embed-v4.0", mock_response)

    assert result.usage.prompt_tokens == 7
    assert result.usage.total_tokens == 7


def test_convert_cohere_embedding_response_empty_vectors() -> None:
    mock_response = _mock_embed_by_type_response(vectors=[])

    result = _convert_cohere_embedding_response("embed-v4.0", mock_response)

    assert len(result.data) == 0
    assert result.object == "list"


def test_convert_cohere_embedding_response_falls_back_to_int8() -> None:
    """When float_ is empty but int8 has data, int8 vectors are returned as floats."""
    mock_response = _mock_embed_by_type_response(vectors=None, int8_vectors=[[1, 2, 3], [4, 5, 6]])

    result = _convert_cohere_embedding_response("embed-v4.0", mock_response)

    assert len(result.data) == 2
    assert result.data[0].embedding == [1.0, 2.0, 3.0]
    assert result.data[1].embedding == [4.0, 5.0, 6.0]


def test_convert_embedding_params_single_string() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    result = CohereProvider._convert_embedding_params("hello world")

    assert result["texts"] == ["hello world"]
    assert result["input_type"] == "search_document"
    assert result["embedding_types"] == ["float"]


def test_convert_embedding_params_list_of_strings() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    result = CohereProvider._convert_embedding_params(["hello", "world"])

    assert result["texts"] == ["hello", "world"]
    assert result["input_type"] == "search_document"


def test_convert_embedding_params_custom_input_type() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    result = CohereProvider._convert_embedding_params("query text", input_type="search_query")

    assert result["texts"] == ["query text"]
    assert result["input_type"] == "search_query"


def test_convert_embedding_params_custom_embedding_types() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    result = CohereProvider._convert_embedding_params("text", embedding_types=["float", "int8"])

    assert result["embedding_types"] == ["float", "int8"]


def test_convert_embedding_params_extra_kwargs() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    result = CohereProvider._convert_embedding_params("text", truncate="END")

    assert result["truncate"] == "END"
    assert result["texts"] == ["text"]


@pytest.mark.asyncio
async def test_aembedding_calls_client() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    mock_response = _mock_embed_by_type_response([[0.1, 0.2, 0.3]])

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(return_value=mock_response)

        provider = CohereProvider(api_key="test-key")
        result = await provider._aembedding("embed-v4.0", "hello world")

        assert isinstance(result, CreateEmbeddingResponse)
        assert result.model == "embed-v4.0"
        assert len(result.data) == 1
        mock_client.embed.assert_called_once()
        call_kwargs = mock_client.embed.call_args[1]
        assert call_kwargs["model"] == "embed-v4.0"
        assert call_kwargs["texts"] == ["hello world"]
        assert call_kwargs["input_type"] == "search_document"


@pytest.mark.asyncio
async def test_aembedding_passes_custom_input_type() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    mock_response = _mock_embed_by_type_response([[0.1, 0.2]])

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(return_value=mock_response)

        provider = CohereProvider(api_key="test-key")
        await provider._aembedding("embed-v4.0", ["query"], input_type="search_query")

        call_kwargs = mock_client.embed.call_args[1]
        assert call_kwargs["input_type"] == "search_query"
        assert call_kwargs["texts"] == ["query"]


def test_patch_messages_preserves_multimodal_user_content() -> None:
    """Verify _patch_messages passes through user messages with image content blocks."""
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
            ],
        },
    ]

    result = _patch_messages(messages)

    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert isinstance(result[0]["content"], list)
    assert len(result[0]["content"]) == 2
    assert result[0]["content"][0] == {"type": "text", "text": "What is in this image?"}
    assert result[0]["content"][1] == {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}


def test_patch_messages_rejects_file_content() -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this document."},
                {
                    "type": "file",
                    "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQK"},
                },
            ],
        },
    ]

    with pytest.raises(UnsupportedParameterError, match="'file content' is not supported for cohere"):
        _patch_messages(messages)


@pytest.mark.asyncio
async def test_completion_with_file_content_raises_before_calling_chat() -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        pytest.raises(UnsupportedParameterError, match="'file content' is not supported for cohere"),
    ):
        await provider._acompletion(
            CompletionParams(
                model_id="command-r7b-12-2024",
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "file", "file": {"file_id": "file-abc123"}}],
                    }
                ],
            )
        )

    mock_chat.assert_not_called()


def test_patch_messages_preserves_base64_image_content() -> None:
    """Verify _patch_messages preserves data URI image content blocks."""
    data_uri = "data:image/png;base64,iVBORw0KGgoAAAANS"
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this."},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]

    result = _patch_messages(messages)

    assert result[0]["content"][1]["image_url"]["url"] == data_uri


def test_patch_messages_multimodal_with_tool_calls() -> None:
    """Image content in earlier user messages is preserved alongside tool call flows."""
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/img.jpg"}},
            ],
        },
        {
            "role": "assistant",
            "content": "Let me look that up.",
            "tool_calls": [{"id": "call_1", "function": {"name": "analyze_image"}}],
        },
        {"role": "tool", "name": "analyze_image", "content": "A cat", "tool_call_id": "call_1"},
        {"role": "assistant", "content": "It's a cat."},
    ]

    result = _patch_messages(messages)

    assert isinstance(result[0]["content"], list)
    assert len(result[0]["content"]) == 2

    assistant_with_tools = result[1]
    assert "content" not in assistant_with_tools
    assert assistant_with_tools["tool_plan"] == "Let me look that up."

    tool_msg = result[2]
    assert "name" not in tool_msg


@pytest.mark.asyncio
async def test_completion_with_image_content() -> None:
    """End-to-end: image content blocks are forwarded to the Cohere chat API."""
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    mock_response = Mock()
    mock_response.id = "resp-img"
    mock_response.created = 0
    mock_response.finish_reason = "COMPLETE"
    mock_response.message = Mock()
    mock_response.message.tool_calls = None
    mock_response.message.tool_plan = None
    text_block = Mock()
    text_block.type = "text"
    text_block.text = "A landscape photo."
    mock_response.message.content = [text_block]
    mock_response.usage = CohereUsage(tokens=UsageTokens(input_tokens=50, output_tokens=10))

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.chat = AsyncMock(return_value=mock_response)

        provider = CohereProvider(api_key="test-key")
        result = await provider._acompletion(
            CompletionParams(
                model_id="command-a-03-2025",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is in this image?"},
                            {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
                        ],
                    }
                ],
            ),
        )

        assert result.choices[0].message.content == "A landscape photo."  # type: ignore[union-attr]

        call_kwargs = mock_client.chat.call_args
        sent_messages = call_kwargs[1]["messages"]
        user_msg = sent_messages[0]
        assert isinstance(user_msg["content"], list)
        assert user_msg["content"][1]["type"] == "image_url"


def test_timeout_is_folded_into_request_options() -> None:
    """Cohere carries a per-request timeout in ``request_options``, not as a top-level keyword."""
    provider = _mk_provider()

    converted = provider._convert_completion_params(
        CompletionParams(model_id="command-a-03-2025", messages=[{"role": "user", "content": "Hi"}]),
        timeout=600,
    )

    assert converted["request_options"] == {"timeout": 600}
    assert "timeout" not in converted


def test_timeout_does_not_override_explicit_request_options() -> None:
    provider = _mk_provider()

    converted = provider._convert_completion_params(
        CompletionParams(model_id="command-a-03-2025", messages=[{"role": "user", "content": "Hi"}]),
        timeout=600,
        request_options={"timeout": 30, "max_retries": 2},
    )

    assert converted["request_options"] == {"timeout": 30, "max_retries": 2}


def test_request_options_absent_when_timeout_not_requested() -> None:
    provider = _mk_provider()

    converted = provider._convert_completion_params(
        CompletionParams(model_id="command-a-03-2025", messages=[{"role": "user", "content": "Hi"}])
    )

    assert "request_options" not in converted


@pytest.mark.asyncio
async def test_list_models_follows_next_page_token() -> None:
    pytest.importorskip("cohere")
    from cohere import ListModelsResponse
    from cohere.types import GetModelResponse

    provider = _mk_provider()
    second_page = "page-2"
    pages = [
        ListModelsResponse(models=[GetModelResponse(name="command-a-03-2025")], next_page_token=second_page),
        ListModelsResponse(models=[GetModelResponse(name="rerank-v3.5")], next_page_token=None),
    ]

    with patch.object(provider.client.models, "list", autospec=True, side_effect=pages) as mock_list:
        models = await provider._alist_models(endpoint="chat", page_size=1)

    assert [model.id for model in models] == ["command-a-03-2025", "rerank-v3.5"]
    assert mock_list.call_args_list[0].kwargs == {"endpoint": "chat", "page_size": 1}
    assert mock_list.call_args_list[1].kwargs == {"endpoint": "chat", "page_size": 1, "page_token": second_page}


@pytest.mark.asyncio
async def test_list_models_single_page_makes_one_call() -> None:
    pytest.importorskip("cohere")
    from cohere import ListModelsResponse
    from cohere.types import GetModelResponse

    provider = _mk_provider()
    page = ListModelsResponse(models=[GetModelResponse(name="embed-v4.0")], next_page_token="")

    with patch.object(provider.client.models, "list", autospec=True, return_value=page) as mock_list:
        models = await provider._alist_models()

    assert [model.id for model in models] == ["embed-v4.0"]
    mock_list.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_token", "next_tokens", "requested_tokens"),
    [
        (None, ["page-2", "page-2"], [None, "page-2"]),
        (None, ["page-2", "page-3", "page-2"], [None, "page-2", "page-3"]),
        ("page-1", ["page-2", "page-1"], ["page-1", "page-2"]),
    ],
)
async def test_list_models_raises_when_a_page_token_repeats(
    start_token: str | None, next_tokens: list[str], requested_tokens: list[str | None]
) -> None:
    pytest.importorskip("cohere")
    from cohere import ListModelsResponse
    from cohere.types import GetModelResponse

    provider = _mk_provider()
    pages = [
        ListModelsResponse(models=[GetModelResponse(name=f"model-{index}")], next_page_token=token)
        for index, token in enumerate(next_tokens)
    ]
    kwargs = {} if start_token is None else {"page_token": start_token}

    with (
        patch.object(provider.client.models, "list", autospec=True, side_effect=pages) as mock_list,
        pytest.raises(ProviderError, match="page token"),
    ):
        await provider._alist_models(**kwargs)

    assert [call.kwargs.get("page_token") for call in mock_list.call_args_list] == requested_tokens


def test_convert_response_maps_cached_tokens() -> None:
    response = _mock_v2chat_text_response("COMPLETE")
    response.usage = CohereUsage(tokens=UsageTokens(input_tokens=3000, output_tokens=5), cached_tokens=2048.0)

    result = _convert_response(response, model="command-a-03-2025")

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 2048


def test_convert_response_without_cached_tokens_has_no_details() -> None:
    result = _convert_response(_mock_v2chat_text_response("COMPLETE"), model="command-a-03-2025")

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is None


def test_streaming_message_end_maps_cached_tokens() -> None:
    chunk = _mock_message_end_chunk("COMPLETE")
    chunk.delta.usage = CohereUsage(tokens=UsageTokens(input_tokens=3000, output_tokens=5), cached_tokens=2048.0)

    result = _create_openai_chunk_from_cohere_chunk(chunk, "command-a-03-2025")

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 2048


def test_streaming_tool_plan_is_reported_as_content() -> None:
    """Streaming: the tool plan Cohere sends before a tool call is content, as in the non-streamed response."""
    events = [
        ToolPlanDeltaV2ChatStreamResponse.model_validate({"delta": {"message": {"tool_plan": "I will look up "}}}),
        ToolPlanDeltaV2ChatStreamResponse.model_validate({"delta": {"message": {"tool_plan": "the weather."}}}),
        ToolCallStartV2ChatStreamResponse.model_validate(
            {
                "index": 0,
                "delta": {"message": {"tool_calls": {"id": "call_1", "function": {"name": "get_weather"}}}},
            }
        ),
        ToolCallDeltaV2ChatStreamResponse.model_validate(
            {"index": 0, "delta": {"message": {"tool_calls": {"function": {"arguments": '{"city": "Paris"}'}}}}}
        ),
        ToolCallEndV2ChatStreamResponse.model_validate({"index": 0}),
        MessageEndV2ChatStreamResponse.model_validate({"delta": {"finish_reason": "TOOL_CALL"}}),
    ]

    completion = accumulate_chunks(
        _create_openai_chunk_from_cohere_chunk(event, "command-a-03-2025") for event in events
    )

    message = completion.choices[0].message
    assert message.content == "I will look up the weather."
    assert message.tool_calls is not None
    assert message.tool_calls[0].function.arguments == '{"city": "Paris"}'  # type: ignore[union-attr]
    assert completion.choices[0].finish_reason == "tool_calls"


def test_streaming_tool_plan_delta_without_text_carries_no_content() -> None:
    result = _create_openai_chunk_from_cohere_chunk(ToolPlanDeltaV2ChatStreamResponse(), "command-a-03-2025")

    assert result.choices[0].delta.content is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("openai_params", "cohere_params"),
    [
        ({"stop": "END"}, {"stop_sequences": ["END"]}),
        ({"stop": ["a", "b"]}, {"stop_sequences": ["a", "b"]}),
        ({"top_p": 0.5}, {"p": 0.5}),
        ({"max_completion_tokens": 64}, {"max_tokens": 64}),
        ({"max_tokens": 32, "max_completion_tokens": 64}, {"max_tokens": 64}),
        ({"max_tokens": 32}, {"max_tokens": 32}),
    ],
)
async def test_openai_style_params_are_renamed_for_chat(
    openai_params: dict[str, Any], cohere_params: dict[str, Any]
) -> None:
    provider = _mk_provider()

    with (
        patch.object(provider.client, "chat", autospec=True) as mock_chat,
        patch("any_llm.providers.cohere.cohere._convert_response", return_value=Mock()),
    ):
        await provider.acompletion(model="model-id", messages=[{"role": "user", "content": "Hello"}], **openai_params)

    sent = mock_chat.call_args.kwargs
    for name in ("stop", "top_p", "max_completion_tokens"):
        assert name not in sent
    for name, value in cohere_params.items():
        assert sent[name] == value


@pytest.mark.asyncio
async def test_openai_style_params_are_renamed_for_chat_stream() -> None:
    provider = _mk_provider()

    with patch.object(
        provider.client, "chat_stream", autospec=True, return_value=_completed_cohere_stream()
    ) as mock_chat_stream:
        result = await provider.acompletion(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            stop="END",
            top_p=0.5,
            max_completion_tokens=64,
            stream=True,
        )
        assert [chunk.choices[0].finish_reason async for chunk in result] == ["stop"]

    sent = mock_chat_stream.call_args.kwargs
    for name in ("stop", "top_p", "max_completion_tokens"):
        assert name not in sent
    assert sent["stop_sequences"] == ["END"]
    assert sent["p"] == 0.5
    assert sent["max_tokens"] == 64


@pytest.mark.asyncio
async def test_aembedding_splits_inputs_over_cohere_limit() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    async def fake_embed(**kwargs: Any) -> Any:
        texts = kwargs["texts"]
        if len(texts) > 96:
            msg = f"total number of texts must be at most 96 - received {len(texts)}"
            raise ValueError(msg)
        return _mock_embed_by_type_response([[float(text)] for text in texts], input_tokens=len(texts))

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(side_effect=fake_embed)

        provider = CohereProvider(api_key="test-key")
        result = await provider._aembedding("embed-v4.0", [str(i) for i in range(200)], input_type="search_query")

    assert [len(call.kwargs["texts"]) for call in mock_client.embed.call_args_list] == [96, 96, 8]
    assert all(call.kwargs["input_type"] == "search_query" for call in mock_client.embed.call_args_list)
    assert [item.index for item in result.data] == list(range(200))
    assert [item.embedding[0] for item in result.data] == [float(i) for i in range(200)]
    assert result.usage.prompt_tokens == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("first_count", [95, 97])
async def test_aembedding_rejects_misaligned_batch_results(first_count: int) -> None:
    provider = _mk_provider()
    provider.client.embed = AsyncMock(
        side_effect=[
            _mock_embed_by_type_response([[0.5]] * first_count, input_tokens=96),
            _mock_embed_by_type_response([[0.75]], input_tokens=1),
        ],
    )

    with pytest.raises(ProviderError, match=rf"Cohere returned {first_count} embeddings for 96 inputs"):
        await provider.aembedding("embed-v4.0", [str(i) for i in range(97)])


@pytest.mark.asyncio
@pytest.mark.parametrize("returned_count", [1, 3])
async def test_aembedding_rejects_mismatched_counts_for_one_text_batch(returned_count: int) -> None:
    provider = _mk_provider()
    provider.client.embed = AsyncMock(return_value=_mock_embed_by_type_response([[0.5]] * returned_count))

    with pytest.raises(ProviderError, match=rf"Cohere returned {returned_count} embeddings for 2 inputs"):
        await provider.aembedding("embed-v4.0", ["first", "second"])


@pytest.mark.asyncio
async def test_aembedding_sends_one_request_at_the_cohere_limit() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(return_value=_mock_embed_by_type_response([[0.5]] * 96, input_tokens=96))

        provider = CohereProvider(api_key="test-key")
        await provider._aembedding("embed-v4.0", [str(i) for i in range(96)], input_type="search_query")

    assert mock_client.embed.call_count == 1
    assert len(mock_client.embed.call_args.kwargs["texts"]) == 96


@pytest.mark.asyncio
async def test_aembedding_does_not_split_a_request_carrying_images() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(return_value=_mock_embed_by_type_response([[0.5]], input_tokens=0))

        provider = CohereProvider(api_key="test-key")
        # Cohere's own batching skips images too: one image per batch would embed it once per batch.
        await provider._aembedding(
            "embed-v4.0",
            [str(i) for i in range(200)],
            input_type="image",
            images=["data:image/png;base64,AAAA"],
        )

    assert mock_client.embed.call_count == 1
    assert len(mock_client.embed.call_args.kwargs["texts"]) == 200
    assert mock_client.embed.call_args.kwargs["images"] == ["data:image/png;base64,AAAA"]


@pytest.mark.asyncio
async def test_aembedding_caps_batches_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere import cohere as cohere_module
    from any_llm.providers.cohere.cohere import CohereProvider

    monkeypatch.setattr(cohere_module, "_MAX_CONCURRENT_EMBEDS", 2)
    in_flight = 0
    peak = 0

    async def fake_embed(**kwargs: Any) -> Any:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return _mock_embed_by_type_response(
            [[float(text)] for text in kwargs["texts"]], input_tokens=len(kwargs["texts"])
        )

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(side_effect=fake_embed)

        provider = CohereProvider(api_key="test-key")
        result = await provider._aembedding("embed-v4.0", [str(i) for i in range(480)], input_type="search_query")

    assert mock_client.embed.call_count == 5
    assert peak == 2
    assert [item.embedding[0] for item in result.data] == [float(i) for i in range(480)]


@pytest.mark.asyncio
async def test_aembedding_batching_false_sends_one_request() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(return_value=_mock_embed_by_type_response([[0.5]] * 200, input_tokens=200))

        provider = CohereProvider(api_key="test-key")
        await provider._aembedding(
            "embed-v4.0", [str(i) for i in range(200)], input_type="search_query", batching=False
        )

    assert mock_client.embed.call_count == 1
    sent = mock_client.embed.call_args.kwargs
    assert len(sent["texts"]) == 200
    # `batching` is the v1 client's parameter, not the v2 endpoint's.
    assert "batching" not in sent


@pytest.mark.asyncio
async def test_aembedding_sends_an_image_only_request_once() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(return_value=_mock_embed_by_type_response([[0.5]], input_tokens=0))

        provider = CohereProvider(api_key="test-key")
        await provider._aembedding(
            "embed-v4.0", [], texts=None, input_type="image", images=["data:image/png;base64,AAAA"]
        )

    assert mock_client.embed.call_count == 1
    sent = mock_client.embed.call_args.kwargs
    assert sent["texts"] is None
    assert sent["images"] == ["data:image/png;base64,AAAA"]


@pytest.mark.asyncio
async def test_aembedding_cancels_pending_batches_when_one_fails() -> None:
    pytest.importorskip("cohere")
    from any_llm.providers.cohere.cohere import CohereProvider

    cancelled: list[str] = []

    async def fake_embed(**kwargs: Any) -> Any:
        first = kwargs["texts"][0]
        if first == "0":
            # Let the other batches start before failing, so there is something to cancel.
            await asyncio.sleep(0.01)
            msg = "upstream failed"
            raise RuntimeError(msg)
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.append(first)
            raise
        return _mock_embed_by_type_response([[float(first)]])

    with patch("any_llm.providers.cohere.cohere.cohere") as mock_cohere:
        mock_client = Mock()
        mock_cohere.AsyncClientV2.return_value = mock_client
        mock_client.embed = AsyncMock(side_effect=fake_embed)

        provider = CohereProvider(api_key="test-key")
        with pytest.raises(RuntimeError, match="upstream failed"):
            await provider._aembedding("embed-v4.0", [str(i) for i in range(200)], input_type="search_query")

    assert cancelled == ["96", "192"]


def test_api_base_is_passed_to_client() -> None:
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("cohere.AsyncClientV2") as mock_client:
        CohereProvider(api_key="test-api-key", api_base="https://proxy.example.com")

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://proxy.example.com")


def test_env_api_base_is_passed_to_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from any_llm.providers.cohere.cohere import CohereProvider

    monkeypatch.setenv("COHERE_BASE_URL", "https://env.example.com")

    with patch("cohere.AsyncClientV2") as mock_client:
        CohereProvider(api_key="test-api-key")

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://env.example.com")


def test_client_args_base_url_is_passed_once() -> None:
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("cohere.AsyncClientV2") as mock_client:
        CohereProvider(api_key="test-api-key", base_url="https://client-args.example.com")

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://client-args.example.com")


def test_client_args_base_url_takes_precedence_over_api_base() -> None:
    from any_llm.providers.cohere.cohere import CohereProvider

    with patch("cohere.AsyncClientV2") as mock_client:
        CohereProvider(
            api_key="test-api-key",
            api_base="https://api-base.example.com",
            base_url="https://client-args.example.com",
        )

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://client-args.example.com")


def test_no_base_url_is_not_passed_to_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from any_llm.providers.cohere.cohere import CohereProvider

    monkeypatch.delenv("COHERE_BASE_URL", raising=False)

    with patch("cohere.AsyncClientV2") as mock_client:
        CohereProvider(api_key="test-api-key")

    mock_client.assert_called_once_with(api_key="test-api-key")
