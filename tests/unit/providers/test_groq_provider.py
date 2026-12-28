from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from pydantic import BaseModel

from any_llm.exceptions import UnsupportedParameterError
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams

groq = pytest.importorskip("groq")


@pytest.mark.asyncio
async def test_stream_with_response_format_passes_to_completion_create() -> None:
    pytest.importorskip("groq")
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.groq import GroqProvider

    response_format = {"type": "json_object"}
    fake_chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": '{"ok": true}'},
                    "finish_reason": "stop",
                }
            ],
        }
    )

    async def _fake_stream() -> AsyncIterator[GroqChatCompletionChunk]:
        yield fake_chunk

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        mock_client = Mock()
        mock_client.chat.completions.create = AsyncMock(return_value=_fake_stream())
        mocked_groq.return_value = mock_client

        provider = GroqProvider(api_key="test-api-key")
        result = await provider._acompletion(
            CompletionParams(
                model_id="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": "Hello"}],
                stream=True,
                response_format=response_format,
            )
        )
        collected = [chunk async for chunk in result]  # type: ignore[union-attr]

    assert len(collected) == 1
    assert collected[0].choices[0].delta.content == '{"ok": true}'
    mock_client.chat.completions.create.assert_awaited_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["stream"] is True
    assert call_kwargs["response_format"] == response_format


@pytest.mark.asyncio
async def test_stream_with_response_format_basemodel() -> None:
    pytest.importorskip("groq")
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.groq import GroqProvider

    class TestOutput(BaseModel):
        foo: str

    fake_chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": '{"foo": "bar"}'},
                    "finish_reason": "stop",
                }
            ],
        }
    )

    async def _fake_stream() -> AsyncIterator[GroqChatCompletionChunk]:
        yield fake_chunk

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        mock_client = Mock()
        mock_client.chat.completions.create = AsyncMock(return_value=_fake_stream())
        mocked_groq.return_value = mock_client

        provider = GroqProvider(api_key="test-api-key")
        result = await provider._acompletion(
            CompletionParams(
                model_id="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": "Hello"}],
                stream=True,
                response_format=TestOutput,
            )
        )
        collected = [chunk async for chunk in result]  # type: ignore[union-attr]

    assert len(collected) == 1
    assert collected[0].choices[0].delta.content == '{"foo": "bar"}'
    mock_client.chat.completions.create.assert_awaited_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["stream"] is True
    assert call_kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "TestOutput",
            "schema": {
                "properties": {"foo": {"title": "Foo", "type": "string"}},
                "required": ["foo"],
                "title": "TestOutput",
                "type": "object",
            },
        },
    }


@pytest.mark.asyncio
async def test_stream_structured_output_via_public_interface() -> None:
    pytest.importorskip("groq")
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.any_llm import AnyLLM

    fake_chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": '{"verdict": "strong_signal"}'},
                    "finish_reason": "stop",
                }
            ],
        }
    )

    async def _fake_stream() -> AsyncIterator[GroqChatCompletionChunk]:
        yield fake_chunk

    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "verdict",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"verdict": {"type": "string"}},
                "required": ["verdict"],
            },
        },
    }

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        mock_client = Mock()
        mock_client.chat.completions.create = AsyncMock(return_value=_fake_stream())
        mocked_groq.return_value = mock_client

        llm = AnyLLM.create("groq", api_key="test-api-key")
        result = await llm.acompletion(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "Give a verdict"}],
            response_format=schema,
            stream=True,
        )
        collected = [chunk async for chunk in result]

    assert len(collected) == 1
    assert collected[0].choices[0].delta.content == '{"verdict": "strong_signal"}'
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["stream"] is True
    assert call_kwargs["response_format"] == schema


@pytest.mark.asyncio
async def test_stream_with_response_format_propagates_upstream_error() -> None:
    pytest.importorskip("groq")
    from any_llm.providers.groq.groq import GroqProvider

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        mock_client = Mock()
        mock_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("Groq service error"))
        mocked_groq.return_value = mock_client

        provider = GroqProvider(api_key="test-api-key")
        with pytest.raises(RuntimeError, match="Groq service error"):
            await provider._acompletion(
                CompletionParams(
                    model_id="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": "Hello"}],
                    stream=True,
                    response_format={"type": "json_object"},
                )
            )


@pytest.mark.asyncio
async def test_unsupported_max_tool_calls_parameter() -> None:
    pytest.importorskip("groq")
    from any_llm.providers.groq.groq import GroqProvider

    provider = GroqProvider(api_key="test-api-key")

    with pytest.raises(UnsupportedParameterError):
        await provider.aresponses("test_model", "test_data", max_tool_calls=3)


@pytest.mark.asyncio
async def test_completion_with_response_format_basemodel() -> None:
    pytest.importorskip("groq")
    from any_llm.providers.groq.groq import GroqProvider

    class TestOutput(BaseModel):
        foo: str

    with (
        patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq,
        patch("any_llm.providers.groq.groq.to_chat_completion") as mocked_to_chat_completion,
    ):
        provider = GroqProvider(api_key="test-api-key")

        mock_response = Mock()
        mocked_groq.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
        mocked_to_chat_completion.return_value = mock_response

        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=TestOutput,
            ),
        )
        call_kwargs = mocked_groq.return_value.chat.completions.create.call_args[1]

        assert call_kwargs["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "TestOutput",
                "schema": {
                    "properties": {"foo": {"title": "Foo", "type": "string"}},
                    "required": ["foo"],
                    "title": "TestOutput",
                    "type": "object",
                },
            },
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_effort", ["auto", "none"])
async def test_reasoning_effort_filtered_out(reasoning_effort: str) -> None:
    """Test that reasoning_effort 'auto' and 'none' are filtered from Groq API calls."""
    pytest.importorskip("groq")
    from any_llm.providers.groq.groq import GroqProvider

    with (
        patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq,
        patch("any_llm.providers.groq.groq.to_chat_completion") as mocked_to_chat_completion,
    ):
        provider = GroqProvider(api_key="test-api-key")

        mock_response = Mock()
        mocked_groq.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
        mocked_to_chat_completion.return_value = mock_response

        await provider._acompletion(
            CompletionParams(
                model_id="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            ),
        )

        call_kwargs = mocked_groq.return_value.chat.completions.create.call_args[1]
        assert "reasoning_effort" not in call_kwargs


def test_stream_options_filtered_out() -> None:
    """stream_options is an OpenAI-only knob (set by the Messages bridge for
    streaming usage); the Groq SDK rejects it, so it must be dropped."""
    pytest.importorskip("groq")
    from any_llm.providers.groq.groq import GroqProvider

    result = GroqProvider._convert_completion_params(
        CompletionParams(
            model_id="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    assert "stream_options" not in result


def test_to_chat_completion_extracts_cached_tokens() -> None:
    """Test that cached tokens from Groq usage are extracted into prompt_tokens_details."""
    from groq.types.chat import ChatCompletion as GroqChatCompletion

    from any_llm.providers.groq.utils import to_chat_completion

    response = GroqChatCompletion.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 4641,
                "completion_tokens": 1817,
                "total_tokens": 6458,
                "prompt_tokens_details": {"cached_tokens": 4608},
                "queue_time": 0.01,
                "prompt_time": 0.02,
                "completion_time": 0.03,
                "total_time": 0.04,
            },
        }
    )

    result = to_chat_completion(response)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 4641
    assert result.usage.completion_tokens == 1817
    assert result.usage.total_tokens == 6458
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 4608
    assert result.usage.model_extra == {
        "queue_time": 0.01,
        "prompt_time": 0.02,
        "completion_time": 0.03,
        "total_time": 0.04,
    }


def test_to_chat_completion_extracts_reasoning_tokens() -> None:
    """Test that reasoning tokens from Groq usage are extracted into completion_tokens_details."""
    from groq.types.chat import ChatCompletion as GroqChatCompletion

    from any_llm.providers.groq.utils import to_chat_completion

    response = GroqChatCompletion.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "4"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 80,
                "completion_tokens": 120,
                "total_tokens": 200,
                "completion_tokens_details": {"reasoning_tokens": 110},
            },
        }
    )

    result = to_chat_completion(response)

    assert result.usage is not None
    assert result.usage.completion_tokens == 120
    assert result.usage.total_tokens == 200
    assert result.usage.completion_tokens_details is not None
    assert result.usage.completion_tokens_details.reasoning_tokens == 110


def test_to_chat_completion_without_cached_tokens() -> None:
    """Test that prompt_tokens_details is None when no cached tokens are present."""
    from groq.types.chat import ChatCompletion as GroqChatCompletion

    from any_llm.providers.groq.utils import to_chat_completion

    response = GroqChatCompletion.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
        }
    )

    result = to_chat_completion(response)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.completion_tokens == 50
    assert result.usage.total_tokens == 150
    assert result.usage.prompt_tokens_details is None
    assert result.usage.completion_tokens_details is None
    assert result.usage.model_extra == {}


@pytest.mark.asyncio
async def test_completion_with_response_format_dataclass() -> None:
    pytest.importorskip("groq")
    from dataclasses import dataclass

    from any_llm.providers.groq.groq import GroqProvider

    @dataclass
    class TestOutput:
        foo: str

    with (
        patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq,
        patch("any_llm.providers.groq.groq.to_chat_completion") as mocked_to_chat_completion,
    ):
        provider = GroqProvider(api_key="test-api-key")

        mock_response = Mock()
        mocked_groq.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
        mocked_to_chat_completion.return_value = mock_response

        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=TestOutput,
            ),
        )
        call_kwargs = mocked_groq.return_value.chat.completions.create.call_args[1]

        assert call_kwargs["response_format"]["type"] == "json_schema"
        assert call_kwargs["response_format"]["json_schema"]["name"] == "TestOutput"
        assert "properties" in call_kwargs["response_format"]["json_schema"]["schema"]


def test_streaming_chunk_extracts_cached_tokens() -> None:
    """Test that streaming chunks correctly extract cached tokens from Groq usage."""
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.utils import _create_openai_chunk_from_groq_chunk

    chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 4641,
                "completion_tokens": 1817,
                "total_tokens": 6458,
                "prompt_tokens_details": {"cached_tokens": 4608},
                "queue_time": 0,
                "prompt_time": 0.02,
                "completion_time": 0.03,
                "total_time": 0.04,
            },
        }
    )

    result = _create_openai_chunk_from_groq_chunk(chunk)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 4641
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 4608
    assert result.usage.model_extra == {
        "queue_time": 0,
        "prompt_time": 0.02,
        "completion_time": 0.03,
        "total_time": 0.04,
    }


def test_streaming_chunk_extracts_reasoning_tokens() -> None:
    """Test that streaming chunks extract reasoning tokens from x_groq usage."""
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.utils import _create_openai_chunk_from_groq_chunk

    chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": "stop",
                }
            ],
            "x_groq": {
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 120,
                    "total_tokens": 200,
                    "completion_tokens_details": {"reasoning_tokens": 110},
                }
            },
        }
    )

    result = _create_openai_chunk_from_groq_chunk(chunk)

    assert result.usage is not None
    assert result.usage.completion_tokens == 120
    assert result.usage.completion_tokens_details is not None
    assert result.usage.completion_tokens_details.reasoning_tokens == 110


def test_streaming_chunk_without_timing_details() -> None:
    """A streaming chunk whose usage omits timing keeps usage extras empty."""
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.utils import _create_openai_chunk_from_groq_chunk

    chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
        }
    )

    result = _create_openai_chunk_from_groq_chunk(chunk)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.model_extra == {}


def test_streaming_chunk_extracts_x_groq_usage_without_choices() -> None:
    """Extract usage from Groq's final usage-only chunk."""
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.utils import _create_openai_chunk_from_groq_chunk

    chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "llama-3.3-70b-versatile",
            "choices": [],
            "x_groq": {
                "usage": {
                    "prompt_tokens": 4641,
                    "completion_tokens": 1817,
                    "total_tokens": 6458,
                    "prompt_tokens_details": {"cached_tokens": 4608},
                    "queue_time": 0,
                    "prompt_time": 0.02,
                    "completion_time": 0.03,
                    "total_time": 0.04,
                }
            },
        }
    )

    result = _create_openai_chunk_from_groq_chunk(chunk)

    assert result.choices == []
    assert result.usage is not None
    assert result.usage.prompt_tokens == 4641
    assert result.usage.completion_tokens == 1817
    assert result.usage.total_tokens == 6458
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 4608
    assert result.usage.model_extra == {
        "queue_time": 0,
        "prompt_time": 0.02,
        "completion_time": 0.03,
        "total_time": 0.04,
    }


def test_streaming_chunk_extracts_x_groq_usage_alongside_finish_reason() -> None:
    """The wire shape any-llm actually sees: usage under x_groq on the finish_reason chunk.

    groq 1.6.0's ``completions.create`` takes no ``stream_options``, so top-level
    ``chunk.usage`` is never populated on this path and ``x_groq.usage`` is the only
    source of streaming usage.
    """
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.utils import _create_openai_chunk_from_groq_chunk

    chunk = GroqChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "llama-3.3-70b-versatile",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "x_groq": {
                "id": "req_01hy",
                "usage": {
                    "prompt_tokens": 23,
                    "completion_tokens": 19,
                    "total_tokens": 42,
                    "queue_time": 0.075,
                    "prompt_time": 0.006,
                    "completion_time": 0.022,
                    "total_time": 0.028,
                },
            },
        }
    )

    result = _create_openai_chunk_from_groq_chunk(chunk)

    assert result.choices[0].finish_reason == "stop"
    assert result.usage is not None
    assert result.usage.prompt_tokens == 23
    assert result.usage.completion_tokens == 19
    assert result.usage.model_extra == {
        "queue_time": 0.075,
        "prompt_time": 0.006,
        "completion_time": 0.022,
        "total_time": 0.028,
    }


def _make_openai_response(text: str):  # type: ignore[no-untyped-def]
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from any_llm.types.responses import Response

    message = ResponseOutputMessage(
        id="msg-1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )
    return Response(
        id="resp-1",
        created_at=0,
        model="test-model",
        object="response",
        output=[message],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


@pytest.mark.asyncio
@patch("any_llm.providers.groq.groq.AsyncOpenAI")
async def test_groq_aresponses_basemodel_uses_parse(mock_openai_class: Mock) -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.responses import ParsedResponse
    from any_llm.utils.structured_output import parse_responses_output

    class City(BaseModel):
        city_name: str

    parsed = parse_responses_output(_make_openai_response('{"city_name": "Paris"}'), City)

    client = AsyncMock()
    client.responses.parse = AsyncMock(return_value=parsed)
    client.responses.create = AsyncMock()
    mock_openai_class.return_value = client

    provider = GroqProvider(api_key="test-api-key")
    result = await provider.aresponses("openai/gpt-oss-20b", "capital of France?", response_format=City)

    client.responses.parse.assert_awaited_once()
    assert client.responses.parse.call_args.kwargs["text_format"] is City
    client.responses.create.assert_not_called()
    assert isinstance(result, ParsedResponse)
    assert result.output_parsed is not None
    assert result.output_parsed.city_name == "Paris"


@pytest.mark.asyncio
@patch("any_llm.providers.groq.groq.AsyncOpenAI")
async def test_groq_aresponses_dataclass_uses_create_and_is_parsed(mock_openai_class: Mock) -> None:
    import dataclasses

    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.responses import ParsedResponse

    @dataclasses.dataclass
    class City:
        city_name: str

    client = AsyncMock()
    client.responses.create = AsyncMock(return_value=_make_openai_response('{"city_name": "Paris"}'))
    client.responses.parse = AsyncMock()
    mock_openai_class.return_value = client

    provider = GroqProvider(api_key="test-api-key")
    result = await provider.aresponses("openai/gpt-oss-20b", "capital of France?", response_format=City)

    client.responses.parse.assert_not_called()
    assert client.responses.create.call_args.kwargs["text"]["format"]["type"] == "json_schema"
    assert isinstance(result, ParsedResponse)
    assert result.output_parsed is not None
    assert result.output_parsed.city_name == "Paris"


@pytest.mark.asyncio
@patch("any_llm.providers.groq.groq.AsyncOpenAI")
async def test_groq_aresponses_dict_response_format_sets_text_format(mock_openai_class: Mock) -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.responses import ParsedResponse

    client = AsyncMock()
    client.responses.create = AsyncMock(return_value=_make_openai_response("{}"))
    client.responses.parse = AsyncMock()
    mock_openai_class.return_value = client

    response_format = {"type": "json_schema", "name": "City", "schema": {"type": "object"}}

    provider = GroqProvider(api_key="test-api-key")
    result = await provider.aresponses("openai/gpt-oss-20b", "hi", response_format=response_format)

    client.responses.parse.assert_not_called()
    assert client.responses.create.call_args.kwargs["text"] == {"format": response_format}
    # A raw dict response_format is passed through unparsed.
    assert not isinstance(result, ParsedResponse)


@pytest.mark.asyncio
@patch("any_llm.providers.groq.groq.AsyncOpenAI")
async def test_groq_aresponses_without_response_format(mock_openai_class: Mock) -> None:
    from any_llm.providers.groq.groq import GroqProvider

    client = AsyncMock()
    client.responses.create = AsyncMock(return_value=_make_openai_response("{}"))
    client.responses.parse = AsyncMock()
    mock_openai_class.return_value = client

    provider = GroqProvider(api_key="test-api-key")
    await provider.aresponses("openai/gpt-oss-20b", "hi")

    client.responses.parse.assert_not_called()
    assert "text" not in client.responses.create.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_replayed_reasoning_content_sent_as_reasoning(stream: bool) -> None:
    """Groq rejects reasoning_content and extra_content on a message, so a bridged replay carries reasoning instead."""
    from any_llm.providers.groq.groq import GroqProvider

    tool_calls = [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]
    with (
        patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq,
        patch("any_llm.providers.groq.groq.to_chat_completion") as mocked_to_chat_completion,
    ):
        provider = GroqProvider(api_key="test-api-key")
        mocked_groq.return_value.chat.completions.create = AsyncMock(return_value=Mock())
        mocked_to_chat_completion.return_value = Mock()

        await provider._acompletion(
            CompletionParams(
                model_id="openai/gpt-oss-120b",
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

        sent = mocked_groq.return_value.chat.completions.create.call_args[1]["messages"]
        assert sent[1] == {"role": "assistant", "content": None, "tool_calls": tool_calls, "reasoning": "need the tool"}


def _mock_speech_client(mocked_groq: Mock, audio: bytes = b"RIFF-fake-wav") -> AsyncMock:
    response = Mock()
    response.read = AsyncMock(return_value=audio)
    create = AsyncMock(return_value=response)
    mocked_groq.return_value.audio.speech.create = create
    return create


@pytest.mark.asyncio
async def test_speech_sends_model_input_voice_and_reads_bytes() -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        create = _mock_speech_client(mocked_groq, audio=b"audio-bytes")
        provider = GroqProvider(api_key="test-api-key")

        result = await provider._aspeech(
            AudioSpeechParams(model_id="canopylabs/orpheus-v1-english", input="Hello there", voice="troy")
        )

    assert result == b"audio-bytes"
    create.assert_awaited_once_with(
        model="canopylabs/orpheus-v1-english", input="Hello there", voice="troy", response_format="wav"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["flac", "mp3", "wav"])
async def test_speech_forwards_supported_response_format(response_format: str) -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        create = _mock_speech_client(mocked_groq)
        provider = GroqProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(
                model_id="canopylabs/orpheus-v1-english",
                input="Hello",
                voice="autumn",
                response_format=response_format,  # type: ignore[arg-type]
            )
        )

    assert create.call_args.kwargs["response_format"] == response_format


@pytest.mark.asyncio
async def test_speech_forwards_extra_kwargs_to_sdk() -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        create = _mock_speech_client(mocked_groq)
        provider = GroqProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(model_id="canopylabs/orpheus-v1-english", input="Hello", voice="autumn"),
            sample_rate=24000,
        )

    assert create.call_args.kwargs["sample_rate"] == 24000


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["opus", "aac", "pcm"])
async def test_speech_rejects_formats_groq_does_not_offer(response_format: str) -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        create = _mock_speech_client(mocked_groq)
        provider = GroqProvider(api_key="test-api-key")

        with pytest.raises(UnsupportedParameterError, match="response_format") as excinfo:
            await provider._aspeech(
                AudioSpeechParams(
                    model_id="canopylabs/orpheus-v1-english",
                    input="Hello",
                    voice="autumn",
                    response_format=response_format,  # type: ignore[arg-type]
                )
            )

    assert response_format in str(excinfo.value)
    create.assert_not_called()


@pytest.mark.asyncio
async def test_speech_forwards_speed() -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        create = _mock_speech_client(mocked_groq)
        provider = GroqProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(model_id="canopylabs/orpheus-v1-english", input="Hello", voice="autumn", speed=1.5)
        )

    assert create.call_args.kwargs["speed"] == 1.5


@pytest.mark.asyncio
async def test_speech_rejects_instructions() -> None:
    from any_llm.providers.groq.groq import GroqProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.groq.groq.AsyncGroq") as mocked_groq:
        create = _mock_speech_client(mocked_groq)
        provider = GroqProvider(api_key="test-api-key")

        with pytest.raises(UnsupportedParameterError, match="instructions"):
            await provider._aspeech(
                AudioSpeechParams(
                    model_id="canopylabs/orpheus-v1-english", input="Hello", voice="autumn", instructions="Speak slowly"
                )
            )

    create.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "env_base", "base_url", "expected_root"),
    [
        (None, None, None, "https://api.groq.com"),
        (None, "https://api.groq.com", None, "https://api.groq.com"),
        (None, "https://proxy.example", None, "https://proxy.example"),
        (None, "https://proxy.example/openai/v1/", None, "https://proxy.example"),
        ("https://proxy.example", None, None, "https://proxy.example"),
        ("https://proxy.example/openai/v1", None, None, "https://proxy.example"),
        ("https://proxy.example/openai/v1/", "https://env.example", None, "https://proxy.example"),
        (None, None, "https://client.example", "https://client.example"),
        (None, "https://env.example", "https://client.example", "https://client.example"),
        ("https://api.example", "https://env.example", "https://client.example/openai/v1/", "https://client.example"),
    ],
)
async def test_chat_and_responses_use_configured_base_url(
    monkeypatch: pytest.MonkeyPatch,
    api_base: str | None,
    env_base: str | None,
    base_url: str | None,
    expected_root: str,
) -> None:
    from any_llm.providers.groq.groq import GroqProvider

    monkeypatch.delenv("GROQ_BASE_URL", raising=False)
    if env_base is not None:
        monkeypatch.setenv("GROQ_BASE_URL", env_base)

    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/responses"):
            return httpx.Response(200, json=_make_openai_response("hi").model_dump(mode="json"))
        return httpx.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http_client:
        provider = GroqProvider(api_key="test-api-key", api_base=api_base, http_client=http_client, base_url=base_url)
        await provider.acompletion("test-model", [{"role": "user", "content": "hello"}])
        await provider.aresponses("test-model", "hello")

    assert [str(request.url) for request in requests] == [
        f"{expected_root}/openai/v1/chat/completions",
        f"{expected_root}/openai/v1/responses",
    ]
    assert all(request.headers["authorization"] == "Bearer test-api-key" for request in requests)


@pytest.mark.parametrize(
    ("details", "expected"),
    [(None, None), ({"cached_tokens": 0}, 0), ({"cached_tokens": 80}, 80)],
)
@pytest.mark.parametrize("usage_field", ["response", "chunk", "x_groq"])
def test_usage_preserves_reported_cached_tokens(
    usage_field: str, details: dict[str, int] | None, expected: int | None
) -> None:
    from groq.types.chat import ChatCompletion as GroqChatCompletion
    from groq.types.chat import ChatCompletionChunk as GroqChatCompletionChunk

    from any_llm.providers.groq.utils import _create_openai_chunk_from_groq_chunk, to_chat_completion

    usage: dict[str, object] = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    if details is not None:
        usage["prompt_tokens_details"] = details
    body: dict[str, object] = {"id": "chatcmpl-123", "created": 1234567890, "model": "model-id", "choices": []}

    result: ChatCompletion | ChatCompletionChunk
    if usage_field == "response":
        body |= {"object": "chat.completion", "usage": usage}
        result = to_chat_completion(GroqChatCompletion.model_validate(body))
    else:
        body["object"] = "chat.completion.chunk"
        body |= {"usage": usage} if usage_field == "chunk" else {"x_groq": {"usage": usage}}
        result = _create_openai_chunk_from_groq_chunk(GroqChatCompletionChunk.model_validate(body))

    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.total_tokens == 150
    if expected is None:
        assert result.usage.prompt_tokens_details is None
    else:
        assert result.usage.prompt_tokens_details is not None
        assert result.usage.prompt_tokens_details.cached_tokens == expected
