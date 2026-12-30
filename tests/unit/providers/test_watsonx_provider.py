import sys
from collections.abc import AsyncIterable, AsyncIterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from any_llm.exceptions import ProviderError
from any_llm.providers.watsonx.utils import (
    _convert_response,
    _convert_streaming_chunk,
    _convert_structured_type_to_watsonx_json,
)
from any_llm.providers.watsonx.watsonx import WatsonxProvider
from any_llm.types.completion import ChatCompletionChunk, CompletionParams

_SKIP_PYTHON_314 = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason="ibm-watsonx-ai is not compatible with Python 3.14+ (StrEnum compatibility issues)",
)


@contextmanager
def mock_watsonx_provider():  # type: ignore[no-untyped-def]
    with (
        patch("any_llm.providers.watsonx.watsonx.ModelInference", create=True) as mock_model_inference,
        patch("any_llm.providers.watsonx.watsonx._convert_response", create=True) as mock_convert_response,
    ):
        mock_model_instance = MagicMock()
        mock_model_inference.return_value = mock_model_instance

        mock_watsonx_response = {"choices": [{"message": {"content": "Hello"}}]}
        mock_model_instance.achat = AsyncMock(return_value=mock_watsonx_response)

        mock_openai_response = MagicMock()
        mock_convert_response.return_value = mock_openai_response

        yield mock_model_instance, mock_convert_response, mock_model_inference


@contextmanager
def mock_watsonx_streaming_provider():  # type: ignore[no-untyped-def]
    with (
        patch("any_llm.providers.watsonx.watsonx.ModelInference", create=True) as mock_model_inference,
        patch(
            "any_llm.providers.watsonx.watsonx._convert_streaming_chunk", create=True
        ) as mock_convert_streaming_chunk,
    ):
        mock_model_instance = MagicMock()
        mock_model_inference.return_value = mock_model_instance

        mock_watsonx_chunk1 = {"choices": [{"delta": {"content": "Hello"}}]}
        mock_watsonx_chunk2 = {"choices": [{"delta": {"content": " World"}}]}

        async def mock_stream() -> AsyncIterator[dict[str, Any]]:
            yield mock_watsonx_chunk1
            yield mock_watsonx_chunk2

        mock_model_instance.achat_stream = AsyncMock(return_value=mock_stream())

        mock_openai_chunk1 = MagicMock()
        mock_openai_chunk2 = MagicMock()
        mock_convert_streaming_chunk.side_effect = [mock_openai_chunk1, mock_openai_chunk2]

        yield mock_model_instance, mock_convert_streaming_chunk, mock_model_inference


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_watsonx_non_streaming() -> None:
    api_key = "test-api-key"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_watsonx_provider() as (mock_model_instance, mock_convert_response, mock_model_inference):
        provider = WatsonxProvider(api_key=api_key)
        result = await provider._acompletion(CompletionParams(model_id="test-model", messages=messages))

        mock_model_inference.assert_called_once()
        call_kwargs = mock_model_inference.call_args[1]
        assert call_kwargs["model_id"] == "test-model"

        mock_model_instance.achat.assert_called_once_with(messages=messages, params={})

        mock_convert_response.assert_called_once()

        assert result == mock_convert_response.return_value


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_watsonx_streaming() -> None:
    api_key = "test-api-key"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_watsonx_streaming_provider() as (mock_model_instance, mock_convert_streaming_chunk, mock_model_inference):
        provider = WatsonxProvider(api_key=api_key)
        result = await provider._acompletion(CompletionParams(model_id="test-model", messages=messages, stream=True))

        mock_model_inference.assert_called_once()
        call_kwargs = mock_model_inference.call_args[1]
        assert call_kwargs["model_id"] == "test-model"

        result_list = []
        assert isinstance(result, AsyncIterable)
        async for chunk in result:
            result_list.append(chunk)

        mock_model_instance.achat_stream.assert_called_once_with(messages=messages, params={})

        assert mock_convert_streaming_chunk.call_count == 2

        assert len(result_list) == 2
        assert result_list is not None


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_watsonx_with_dataclass_response_format() -> None:
    """Test that dataclass response_format inlines JSON instruction into messages."""
    from dataclasses import dataclass

    @dataclass
    class TestOutput:
        name: str
        value: int

    api_key = "test-api-key"
    messages = [{"role": "user", "content": "Generate a person"}]

    with mock_watsonx_provider() as (mock_model_instance, _mock_convert_response, _mock_model_inference):
        provider = WatsonxProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id="test-model", messages=messages, response_format=TestOutput)
        )

        call_args = mock_model_instance.achat.call_args[1]
        modified_messages = call_args["messages"]
        assert len(modified_messages) == 1
        assert "JSON object" in modified_messages[0]["content"]
        assert "Generate a person" in modified_messages[0]["content"]
        assert "name" in modified_messages[0]["content"]
        assert "value" in modified_messages[0]["content"]


@dataclass
class _NameDataclass:
    name: str


class _NameModel(BaseModel):
    name: str


@_SKIP_PYTHON_314
@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", [_NameDataclass, _NameModel])
async def test_watsonx_response_format_keeps_content_parts(response_format: type) -> None:
    image_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    text_part = {"type": "text", "text": "Who is this?"}
    original_message = {"role": "user", "content": [text_part, image_part]}
    messages = [original_message]

    with mock_watsonx_provider() as (mock_model_instance, _mock_convert_response, _mock_model_inference):
        provider = WatsonxProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id="test-model", messages=messages, response_format=response_format)
        )

        content = mock_model_instance.achat.call_args[1]["messages"][0]["content"]
        assert isinstance(content, list)
        assert content[0]["type"] == "text"
        assert "JSON object" in content[0]["text"]
        assert "name" in content[0]["text"]
        assert content[1:] == [text_part, image_part]
        assert original_message["content"] == [text_part, image_part]


def test_convert_structured_type_to_watsonx_json_requires_user_last_message() -> None:
    messages = [{"role": "assistant", "content": "Hi"}]

    with pytest.raises(ValueError, match="Last message is not a user message"):
        _convert_structured_type_to_watsonx_json(_NameModel, messages)


@_SKIP_PYTHON_314
def test_watsonx_SUPPORTS_COMPLETION_STREAMING() -> None:
    """Test that WatsonxProvider correctly advertises streaming support."""
    provider = WatsonxProvider(api_key="test-key")
    assert provider.SUPPORTS_COMPLETION_STREAMING is True


@_SKIP_PYTHON_314
@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_effort", ["auto", "none"])
async def test_reasoning_effort_filtered_out_in_acompletion(reasoning_effort: str) -> None:
    """Test that reasoning_effort 'auto' and 'none' are set to None in _acompletion."""
    with mock_watsonx_provider() as (mock_model_instance, _mock_convert_response, _mock_model_inference):
        provider = WatsonxProvider(api_key="test-api-key")
        params = CompletionParams(
            model_id="test-model",
            messages=[{"role": "user", "content": "Hello"}],
            reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
        )
        await provider._acompletion(params)

        assert params.reasoning_effort is None
        call_kwargs = mock_model_instance.achat.call_args[1]
        assert "reasoning_effort" not in call_kwargs.get("params", {})


@pytest.mark.parametrize("reasoning_effort", ["auto", "none"])
def test_convert_completion_params_filters_reasoning_effort(reasoning_effort: str) -> None:
    """Test that _convert_completion_params filters out reasoning_effort 'auto' and 'none'."""
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
    )
    result = WatsonxProvider._convert_completion_params(params)
    assert "reasoning_effort" not in result


def test_convert_completion_params_drops_stream_options() -> None:
    """stream_options is an OpenAI-only knob (set by the Messages bridge for
    streaming usage). Watsonx merges the params dict straight into its chat
    payload, so it must be dropped rather than forwarded as an unsupported field."""
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    result = WatsonxProvider._convert_completion_params(params)
    assert "stream_options" not in result


def test_convert_streaming_chunk_with_tool_calls() -> None:
    """Test streaming chunk conversion with tool calls."""
    chunk = {
        "created": 123456,
        "model": "test-model",
        "choices": [
            {
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-123",
                            "index": 0,
                            "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    result = _convert_streaming_chunk(chunk)

    assert len(result.choices) == 1
    assert result.choices[0].delta.tool_calls is not None
    assert len(result.choices[0].delta.tool_calls) == 1
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.id == "call-123"
    assert tool_call.index == 0
    assert tool_call.function is not None
    assert tool_call.function.name == "get_weather"
    assert tool_call.function.arguments == '{"location": "Paris"}'


def test_convert_streaming_chunk_with_multiple_tool_calls() -> None:
    """Test streaming chunk conversion with multiple tool calls."""
    chunk = {
        "created": 123456,
        "model": "test-model",
        "choices": [
            {
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call-1", "index": 0, "function": {"name": "func_a", "arguments": "{}"}},
                        {"id": "call-2", "index": 1, "function": {"name": "func_b", "arguments": "{}"}},
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    result = _convert_streaming_chunk(chunk)

    assert result.choices[0].delta.tool_calls is not None
    assert len(result.choices[0].delta.tool_calls) == 2
    assert result.choices[0].delta.tool_calls[0].function is not None
    assert result.choices[0].delta.tool_calls[0].function.name == "func_a"
    assert result.choices[0].delta.tool_calls[1].function is not None
    assert result.choices[0].delta.tool_calls[1].function.name == "func_b"


def test_convert_streaming_chunk_with_tool_calls_missing_fields() -> None:
    """Test streaming chunk handles tool calls with missing optional fields."""
    chunk = {
        "created": 123456,
        "model": "test-model",
        "choices": [
            {
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "func", "arguments": "{}"}},
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    result = _convert_streaming_chunk(chunk)

    assert result.choices[0].delta.tool_calls is not None
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.id is not None
    assert tool_call.id.startswith("call_")


def test_convert_streaming_chunk_keeps_tool_call_id_on_first_delta_only() -> None:
    """Argument deltas after a call's first delta carry no id, so clients joining deltas by id see one call."""

    def tool_call_chunk(tool_call: dict[str, Any]) -> dict[str, Any]:
        return {
            "created": 123456,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"tool_calls": [tool_call]}, "finish_reason": None}],
        }

    first = {"index": 0, "id": "call_01a1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
    second = {"index": 0, "function": {"arguments": "{"}}
    third = {"index": 0, "function": {"arguments": '"location":"Paris"}'}}

    deltas = [
        _convert_streaming_chunk(tool_call_chunk(tc)).choices[0].delta.tool_calls[0]  # type: ignore[index]
        for tc in (first, second, third)
    ]

    assert [delta.id for delta in deltas] == ["call_01a1", None, None]
    assert [delta.type for delta in deltas] == ["function", None, None]
    assert "".join(delta.function.arguments or "" for delta in deltas) == '{"location":"Paris"}'  # type: ignore[union-attr]


def test_convert_streaming_chunk_with_text_content() -> None:
    """Test streaming chunk conversion with text content."""
    chunk = {
        "created": 123456,
        "model": "test-model",
        "choices": [
            {
                "delta": {"content": "Hello world", "role": "assistant"},
                "finish_reason": "stop",
            }
        ],
    }

    result = _convert_streaming_chunk(chunk)

    assert result.choices[0].delta.content == "Hello world"
    assert result.choices[0].delta.role == "assistant"
    assert result.choices[0].finish_reason == "stop"


def test_convert_streaming_chunk_with_usage() -> None:
    """Test streaming chunk conversion with usage metadata."""
    chunk = {
        "created": 123456,
        "model": "test-model",
        "choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    result = _convert_streaming_chunk(chunk)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.total_tokens == 15


def test_convert_streaming_chunk_without_usage() -> None:
    """Test streaming chunk conversion without usage metadata."""
    chunk = {
        "created": 123456,
        "model": "test-model",
        "choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}],
    }

    result = _convert_streaming_chunk(chunk)

    assert result.usage is None


def test_convert_streaming_chunk_empty_choices() -> None:
    """Test streaming chunk conversion with empty choices."""
    chunk = {"created": 123456, "model": "test-model", "choices": []}

    result = _convert_streaming_chunk(chunk)

    assert result.choices == []


def test_per_request_timeout_is_declared_unsupported() -> None:
    """watsonx forwards these kwargs as generation parameters, so the base class rejects a timeout."""
    assert WatsonxProvider.TIMEOUT_SUPPORT == "unsupported"


def _watsonx_stream_chunk(finish_reason: str | None, *, choices: bool = True) -> dict[str, Any]:
    choice = {"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": finish_reason}
    return {"id": "chat-test", "created": 1, "model": "test-model", "choices": [choice] if choices else []}


async def _watsonx_completion_stream(chunks: list[dict[str, Any]]) -> AsyncIterator[ChatCompletionChunk]:
    async def stream() -> AsyncIterator[dict[str, Any]]:
        for chunk in chunks:
            yield chunk

    with patch("any_llm.providers.watsonx.watsonx.ModelInference", create=True) as mock_model_inference:
        mock_model_inference.return_value.achat_stream = AsyncMock(return_value=stream())
        provider = WatsonxProvider(api_key="test-api-key")
        result = await provider.acompletion(
            model="test-model", messages=[{"role": "user", "content": "Hello"}], stream=True
        )
        async for chunk in result:
            yield chunk


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_stream_raises_when_it_ends_before_finish_reason() -> None:
    stream = _watsonx_completion_stream([_watsonx_stream_chunk(None), _watsonx_stream_chunk(None)])

    assert [(await anext(stream)).choices[0].delta.content for _ in range(2)] == ["Hi", "Hi"]
    with pytest.raises(ProviderError, match=r"finish_reason for choice\(s\) \[0\]"):
        await anext(stream)


@_SKIP_PYTHON_314
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        [_watsonx_stream_chunk(None), _watsonx_stream_chunk("stop")],
        [_watsonx_stream_chunk("stop"), _watsonx_stream_chunk(None)],
        [_watsonx_stream_chunk("stop"), _watsonx_stream_chunk(None, choices=False)],
        [],
    ],
    ids=["finished", "choice-repeated-after-finish", "trailing-usage-only", "empty"],
)
async def test_stream_ends_normally(chunks: list[dict[str, Any]]) -> None:
    assert len([chunk async for chunk in _watsonx_completion_stream(chunks)]) == len(chunks)


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_streamed_chunks_share_one_id() -> None:
    """OpenAI clients group a stream by id, so every chunk must reuse the stream's id."""

    first = [
        chunk
        async for chunk in _watsonx_completion_stream(
            [_watsonx_stream_chunk(None), _watsonx_stream_chunk(None), _watsonx_stream_chunk("stop")]
        )
    ]
    second = [
        chunk
        async for chunk in _watsonx_completion_stream([_watsonx_stream_chunk(None), _watsonx_stream_chunk("stop")])
    ]

    assert len(first) == 3
    assert len({chunk.id for chunk in first}) == 1
    assert first[0].id.startswith("chatcmpl-")
    # Separate completions keep separate ids.
    assert second[0].id != first[0].id


_USAGE_WITH_DETAILS = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15,
    "prompt_tokens_details": {"cached_tokens": 4},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


def test_convert_response_keeps_cached_and_reasoning_tokens() -> None:
    response = {
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": _USAGE_WITH_DETAILS,
    }

    usage = _convert_response(response).usage

    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2


def test_convert_streaming_chunk_keeps_cached_and_reasoning_tokens() -> None:
    chunk = {"created": 123456, "model": "test-model", "choices": [], "usage": _USAGE_WITH_DETAILS}

    usage = _convert_streaming_chunk(chunk).usage

    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2


@pytest.mark.parametrize(
    "response_format",
    [
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"name": "user", "schema": {"type": "object"}}},
        {"type": "text"},
    ],
    ids=["json_object", "json_schema", "text"],
)
def test_convert_completion_params_forwards_dict_response_format(response_format: dict[str, Any]) -> None:
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=response_format,
    )
    result = WatsonxProvider._convert_completion_params(params)
    assert result["response_format"] == response_format


@pytest.mark.parametrize(
    "response_format",
    [None, _NameModel, _NameDataclass],
    ids=["none", "pydantic_model", "dataclass"],
)
def test_convert_completion_params_excludes_non_dict_response_format(
    response_format: type[BaseModel] | type[Any] | None,
) -> None:
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=response_format,
    )
    result = WatsonxProvider._convert_completion_params(params)
    assert "response_format" not in result


def test_convert_completion_params_kwargs_overrides_dict_response_format() -> None:
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format={"type": "json_object"},
    )
    override_format = {"type": "text"}
    result = WatsonxProvider._convert_completion_params(params, response_format=override_format)
    assert result["response_format"] == override_format


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_watsonx_non_streaming_forwards_dict_response_format() -> None:
    messages = [{"role": "user", "content": "Return JSON"}]
    response_format = {"type": "json_object"}

    with mock_watsonx_provider() as (mock_model_instance, _mock_convert_response, _mock_model_inference):
        provider = WatsonxProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id="test-model", messages=messages, response_format=response_format)
        )

        mock_model_instance.achat.assert_called_once_with(
            messages=messages,
            params={"response_format": response_format},
        )


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_watsonx_streaming_forwards_dict_response_format() -> None:
    messages = [{"role": "user", "content": "Return JSON"}]
    response_format = {"type": "json_schema", "json_schema": {"name": "user", "schema": {"type": "object"}}}

    with mock_watsonx_streaming_provider() as (
        mock_model_instance,
        _mock_convert_streaming_chunk,
        _mock_model_inference,
    ):
        provider = WatsonxProvider(api_key="test-api-key")
        result = await provider._acompletion(
            CompletionParams(model_id="test-model", messages=messages, response_format=response_format, stream=True)
        )

        assert isinstance(result, AsyncIterable)
        chunks = [chunk async for chunk in result]
        assert len(chunks) == 2

        mock_model_instance.achat_stream.assert_called_once_with(
            messages=messages,
            params={"response_format": response_format},
        )
