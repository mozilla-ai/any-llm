from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import BaseModel

from any_llm.providers.cerebras.cerebras import CerebrasProvider
from any_llm.providers.cerebras.utils import _convert_response, _create_openai_chunk_from_cerebras_chunk
from any_llm.types.completion import CompletionParams


@pytest.mark.asyncio
async def test_stream_with_response_format_passes_to_completion_create() -> None:
    response_format = {"type": "json_object"}

    async def _stream() -> Any:
        if False:
            yield None

    with patch("any_llm.providers.cerebras.cerebras.cerebras") as mock_cerebras:
        mock_client = Mock()
        mock_client.chat.completions.create = AsyncMock(return_value=_stream())
        mock_cerebras.AsyncCerebras.return_value = mock_client
        provider = CerebrasProvider(api_key="test-api-key")

        result = await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                stream=True,
                response_format=response_format,
            )
        )
        collected = [chunk async for chunk in result]  # type: ignore[union-attr]

    assert collected == []
    mock_client.chat.completions.create.assert_awaited_once_with(
        model="model-id",
        messages=[{"role": "user", "content": "Hello"}],
        stream=True,
        response_format=response_format,
    )


def test_convert_response_extracts_reasoning() -> None:
    response_data = {
        "id": "test-id",
        "model": "llama-3.3-70b",
        "created": 1234567890,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello!",
                    "reasoning": "The user asked me to say hello, so I will respond with a greeting.",
                    "tool_calls": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    result = _convert_response(response_data)

    assert result.choices[0].message.content == "Hello!"
    assert result.choices[0].message.reasoning is not None
    assert (
        result.choices[0].message.reasoning.content
        == "The user asked me to say hello, so I will respond with a greeting."
    )


def test_convert_response_without_reasoning() -> None:
    response_data = {
        "id": "test-id",
        "model": "llama-3.3-70b",
        "created": 1234567890,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello!",
                    "tool_calls": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    result = _convert_response(response_data)

    assert result.choices[0].message.content == "Hello!"
    assert result.choices[0].message.reasoning is None


def test_convert_chunk_extracts_reasoning() -> None:
    from unittest.mock import Mock

    mock_chunk = Mock()
    mock_chunk.id = "test-chunk-id"
    mock_chunk.model = "llama-3.3-70b"
    mock_chunk.created = 1234567890

    mock_delta = Mock()
    mock_delta.content = "Hello!"
    mock_delta.role = "assistant"
    mock_delta.reasoning = "Thinking about the greeting..."
    mock_delta.tool_calls = None

    mock_choice = Mock()
    mock_choice.delta = mock_delta
    mock_choice.finish_reason = None

    mock_chunk.choices = [mock_choice]
    mock_chunk.usage = None

    result = _create_openai_chunk_from_cerebras_chunk(mock_chunk)

    assert result.choices[0].delta.content == "Hello!"
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "Thinking about the greeting..."


def test_convert_chunk_without_reasoning() -> None:
    from unittest.mock import Mock

    mock_chunk = Mock()
    mock_chunk.id = "test-chunk-id"
    mock_chunk.model = "llama-3.3-70b"
    mock_chunk.created = 1234567890

    mock_delta = Mock()
    mock_delta.content = "Hello!"
    mock_delta.role = "assistant"
    mock_delta.reasoning = None
    mock_delta.tool_calls = None

    mock_choice = Mock()
    mock_choice.delta = mock_delta
    mock_choice.finish_reason = None

    mock_chunk.choices = [mock_choice]
    mock_chunk.usage = None

    result = _create_openai_chunk_from_cerebras_chunk(mock_chunk)

    assert result.choices[0].delta.content == "Hello!"
    assert "reasoning" not in result.choices[0].delta.model_dump(exclude_none=True)


@pytest.mark.asyncio
async def test_completion_with_dataclass_response_format() -> None:
    """Test that dataclass response_format is converted to JSON schema for Cerebras."""
    from dataclasses import dataclass

    @dataclass
    class TestOutput:
        name: str
        value: int

    with patch("any_llm.providers.cerebras.cerebras.cerebras") as mock_cerebras:
        mock_client = Mock()
        mock_cerebras.AsyncCerebras.return_value = mock_client

        mock_response = Mock()
        mock_response.model_dump.return_value = {
            "id": "test-id",
            "model": "llama-3.3-70b",
            "created": 1234567890,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        provider = CerebrasProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="llama-3.3-70b",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=TestOutput,
            ),
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["response_format"]["type"] == "json_schema"
        assert call_kwargs["response_format"]["json_schema"]["name"] == "response_schema"
        assert call_kwargs["response_format"]["json_schema"]["strict"] is True
        schema = call_kwargs["response_format"]["json_schema"]["schema"]
        assert "properties" in schema
        assert schema["additionalProperties"] is False


@pytest.mark.asyncio
async def test_completion_response_format_schema_is_strict() -> None:
    """Cerebras rejects strict=True unless every object sets additionalProperties: false."""

    class Address(BaseModel):
        city: str

    class Person(BaseModel):
        name: str
        address: Address

    with patch("any_llm.providers.cerebras.cerebras.cerebras") as mock_cerebras:
        mock_client = Mock()
        mock_cerebras.AsyncCerebras.return_value = mock_client

        mock_response = Mock()
        mock_response.model_dump.return_value = {
            "id": "test-id",
            "model": "llama-3.3-70b",
            "created": 1234567890,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        provider = CerebrasProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="llama-3.3-70b",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=Person,
            ),
        )

        schema = mock_client.chat.completions.create.call_args[1]["response_format"]["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["$defs"]["Address"]["additionalProperties"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_effort", ["auto", "none"])
async def test_reasoning_effort_filtered_out(reasoning_effort: str) -> None:
    """Test that reasoning_effort 'auto' and 'none' are filtered from Cerebras API calls."""
    with patch("any_llm.providers.cerebras.cerebras.cerebras") as mock_cerebras:
        mock_client = Mock()
        mock_cerebras.AsyncCerebras.return_value = mock_client

        mock_response = Mock()
        mock_response.model_dump.return_value = {
            "id": "test-id",
            "model": "llama-3.3-70b",
            "created": 1234567890,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        provider = CerebrasProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="llama-3.3-70b",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            ),
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert "reasoning_effort" not in call_kwargs


async def _no_chunks() -> AsyncIterator[Any]:
    return
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_replayed_reasoning_content_sent_as_reasoning(stream: bool) -> None:
    """Cerebras rejects reasoning_content and extra_content on a message, so a bridged replay carries reasoning instead."""
    tool_calls = [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]
    with patch("any_llm.providers.cerebras.cerebras.cerebras") as mock_cerebras:
        mock_client = Mock()
        mock_cerebras.AsyncCerebras.return_value = mock_client

        mock_response = Mock()
        mock_response.model_dump.return_value = {
            "id": "test-id",
            "model": "gpt-oss-120b",
            "created": 1234567890,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        mock_client.chat.completions.create = AsyncMock(return_value=_no_chunks() if stream else mock_response)

        provider = CerebrasProvider(api_key="test-api-key")
        result = await provider._acompletion(
            CompletionParams(
                model_id="gpt-oss-120b",
                messages=[
                    {"role": "user", "content": "Weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": tool_calls,
                        "reasoning_content": "need the tool",
                        "extra_content": {"anthropic": {"signature": "sig"}},
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "Error: unavailable"},
                ],
                stream=stream,
            ),
        )
        if isinstance(result, AsyncIterator):
            async for _ in result:
                pass

        sent = mock_client.chat.completions.create.call_args[1]["messages"]
        assert sent[1] == {"role": "assistant", "content": None, "tool_calls": tool_calls, "reasoning": "need the tool"}


def test_convert_chunk_keeps_every_choice() -> None:
    from unittest.mock import Mock

    def make_choice(index: int, content: str) -> Mock:
        choice = Mock()
        choice.index = index
        choice.finish_reason = None
        choice.delta = Mock(content=content, role=None, tool_calls=None, reasoning=None)
        return choice

    mock_chunk = Mock(id="chunk-id", model="llama-3.3-70b", created=1, usage=None)
    mock_chunk.choices = [make_choice(0, "first"), make_choice(1, "second")]

    result = _create_openai_chunk_from_cerebras_chunk(mock_chunk)

    assert [(choice.index, choice.delta.content) for choice in result.choices] == [(0, "first"), (1, "second")]


def test_convert_chunk_without_choices_keeps_choices_empty() -> None:
    from unittest.mock import Mock

    mock_chunk = Mock(id="chunk-id", model="llama-3.3-70b", created=1, usage=None)
    mock_chunk.choices = []

    result = _create_openai_chunk_from_cerebras_chunk(mock_chunk)

    assert result.choices == []


def test_convert_chunk_without_choices_attribute_keeps_choices_empty() -> None:
    from unittest.mock import Mock

    mock_chunk = Mock(spec=["id"])

    result = _create_openai_chunk_from_cerebras_chunk(mock_chunk)

    assert result.choices == []


@pytest.mark.asyncio
async def test_stream_of_choiceless_chunks_ends_normally() -> None:
    from cerebras.cloud.sdk.types.chat.chat_completion import ChatChunkResponse

    raw = ChatChunkResponse.model_construct(
        id="c", created=1, model="m", object="chat.completion.chunk", choices=[], usage=None
    )

    async def sdk_stream() -> AsyncIterator[ChatChunkResponse]:
        yield raw

    with patch("any_llm.providers.cerebras.cerebras.cerebras.AsyncCerebras") as client_class:
        client_class.return_value.chat.completions.create = AsyncMock(return_value=sdk_stream())
        provider = CerebrasProvider(api_key="test-api-key")

    result = await provider._acompletion(
        CompletionParams(model_id="m", messages=[{"role": "user", "content": "Hi"}], stream=True)
    )
    chunks = [chunk async for chunk in result]  # type: ignore[union-attr]

    assert [chunk.choices for chunk in chunks] == [[]]


_CEREBRAS_CACHED_USAGE = {
    "prompt_tokens": 2048,
    "completion_tokens": 5,
    "total_tokens": 2053,
    "prompt_tokens_details": {"cached_tokens": 1920},
}


def test_convert_response_keeps_cached_tokens() -> None:
    result = _convert_response({"id": "r", "model": "m", "choices": [], "usage": _CEREBRAS_CACHED_USAGE})

    assert result.usage is not None
    assert result.usage.prompt_tokens == 2048
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 1920


def test_create_chunk_keeps_cached_tokens() -> None:
    from cerebras.cloud.sdk.types.chat.chat_completion import ChatChunkResponseUsage

    mock_chunk = Mock(id="chunk-id", model="llama-3.3-70b", created=1)
    mock_chunk.choices = []
    mock_chunk.usage = ChatChunkResponseUsage.model_validate(_CEREBRAS_CACHED_USAGE)

    result = _create_openai_chunk_from_cerebras_chunk(mock_chunk)

    assert result.usage is not None
    assert result.usage.total_tokens == 2053
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 1920


def test_convert_completion_params_forwards_stream_options_when_streaming() -> None:
    params = CompletionParams(
        model_id="m",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        stream_options={"include_usage": True},
    )

    assert CerebrasProvider._convert_completion_params(params)["stream_options"] == {"include_usage": True}


def test_convert_completion_params_drops_stream_options_when_not_streaming() -> None:
    params = CompletionParams(
        model_id="m",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        stream_options={"include_usage": True},
    )

    assert "stream_options" not in CerebrasProvider._convert_completion_params(params)


def test_api_base_is_passed_to_client() -> None:
    with patch("any_llm.providers.cerebras.cerebras.cerebras.AsyncCerebras") as mock_client:
        CerebrasProvider(api_key="test-api-key", api_base="https://proxy.example.com/v1")

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://proxy.example.com")


def test_env_api_base_is_passed_to_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CEREBRAS_API_BASE", "https://env.example.com/v1")

    with patch("any_llm.providers.cerebras.cerebras.cerebras.AsyncCerebras") as mock_client:
        CerebrasProvider(api_key="test-api-key")

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://env.example.com")


def test_client_args_base_url_is_passed_once() -> None:
    with patch("any_llm.providers.cerebras.cerebras.cerebras.AsyncCerebras") as mock_client:
        CerebrasProvider(api_key="test-api-key", base_url="https://client-args.example.com/v1")

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://client-args.example.com")


def test_client_args_base_url_takes_precedence_over_api_base() -> None:
    with patch("any_llm.providers.cerebras.cerebras.cerebras.AsyncCerebras") as mock_client:
        CerebrasProvider(
            api_key="test-api-key",
            api_base="https://api-base.example.com/v1",
            base_url="https://client-args.example.com/v1",
        )

    mock_client.assert_called_once_with(api_key="test-api-key", base_url="https://client-args.example.com")


def test_empty_env_api_base_uses_sdk_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CEREBRAS_API_BASE", "")

    with patch("any_llm.providers.cerebras.cerebras.cerebras.AsyncCerebras") as mock_client:
        CerebrasProvider(api_key="test-api-key")

    mock_client.assert_called_once_with(api_key="test-api-key", base_url=None)


@pytest.mark.parametrize(
    "api_base",
    [
        "https://proxy.example.com",
        "https://proxy.example.com/",
        "https://proxy.example.com/v1",
        "https://proxy.example.com/v1/",
    ],
)
def test_api_base_with_or_without_v1_gives_one_v1_in_request_path(api_base: str) -> None:
    provider = CerebrasProvider(api_key="test-api-key", api_base=api_base)

    url = provider.client._prepare_url("/v1/chat/completions")

    assert str(url) == "https://proxy.example.com/v1/chat/completions"
