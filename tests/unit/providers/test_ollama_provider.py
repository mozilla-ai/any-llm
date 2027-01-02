import json
import logging
import os
import time
from collections.abc import AsyncIterator, Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from ollama import ChatResponse as OllamaChatResponse
from ollama import Message as OllamaMessage

from any_llm.exceptions import InvalidRequestError, ProviderError
from any_llm.providers.ollama.ollama import OllamaProvider
from any_llm.providers.ollama.utils import (
    _create_chat_completion_from_ollama_response,
    _create_openai_chunk_from_ollama_chunk,
)
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams
from any_llm.utils.streaming import ChatCompletionAccumulator


async def _completed_stream() -> AsyncIterator[OllamaChatResponse]:
    yield OllamaChatResponse(
        model="llama3.1",
        message=OllamaMessage(role="assistant", content=""),
        done=True,
        done_reason="stop",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("max_tokens", "max_completion_tokens", "num_predict", "expected_num_predict"),
    [
        (None, None, None, None),
        (101, None, None, 101),
        (None, 202, None, 202),
        (101, 202, None, 202),
        (101, 202, 303, 303),
    ],
)
async def test_completion_converts_output_token_limits_to_num_predict(
    stream: bool,
    max_tokens: int | None,
    max_completion_tokens: int | None,
    num_predict: int | None,
    expected_num_predict: int | None,
) -> None:
    provider_kwargs = {} if num_predict is None else {"num_predict": num_predict}
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=max_tokens,
        max_completion_tokens=max_completion_tokens,
        stream=stream,
    )

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream() if stream else Mock())

        if stream:
            result = await provider._acompletion(params, **provider_kwargs)
            async for _ in result:  # type: ignore[union-attr]
                pass
        else:
            with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
                await provider._acompletion(params, **provider_kwargs)

        options = provider.client.chat.call_args.kwargs["options"]

    if expected_num_predict is None:
        assert "num_predict" not in options
    else:
        assert options["num_predict"] == expected_num_predict
    assert "max_tokens" not in options
    assert "max_completion_tokens" not in options


@pytest.mark.parametrize(
    ("stop", "expected"),
    [("END", ["END"]), (["END", "STOP"], ["END", "STOP"])],
)
def test_convert_completion_params_wraps_string_stop(stop: str | list[str], expected: list[str]) -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "hi"}],
        stop=stop,
    )

    result = OllamaProvider._convert_completion_params(params)

    assert result["stop"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_string_stop_is_sent_as_list_in_options(stream: bool) -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
        stream=stream,
        stop="END",
    )

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream() if stream else Mock())

        if stream:
            result = await provider._acompletion(params)
            async for _ in result:  # type: ignore[union-attr]
                pass
        else:
            with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
                await provider._acompletion(params)

        call_kwargs = provider.client.chat.call_args.kwargs

    assert call_kwargs["options"]["stop"] == ["END"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("keep_alive", [0, "10m", None])
async def test_keep_alive_is_passed_top_level(stream: bool, keep_alive: int | str | None) -> None:
    """keep_alive is a request field in Ollama; inside options it is ignored."""
    provider_kwargs = {} if keep_alive is None else {"keep_alive": keep_alive}
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
        stream=stream,
    )

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream() if stream else Mock())

        if stream:
            result = await provider._acompletion(params, **provider_kwargs)
            async for _ in result:  # type: ignore[union-attr]
                pass
        else:
            with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
                await provider._acompletion(params, **provider_kwargs)

        call_kwargs = provider.client.chat.call_args.kwargs

    assert call_kwargs["keep_alive"] == keep_alive
    assert "keep_alive" not in call_kwargs["options"]


@pytest.mark.parametrize(
    ("max_tokens", "max_completion_tokens", "num_predict", "expected_num_predict", "expected_warning"),
    [
        (101, 202, None, 202, "Ignoring max_tokens (101) in favor of max_completion_tokens (202)."),
        (101, 202, 303, 303, "Ignoring the requested output token limit (202) because num_predict (303) is set."),
        (101, None, 303, 303, "Ignoring the requested output token limit (101) because num_predict (303) is set."),
        (101, None, None, 101, None),
        (None, 202, None, 202, None),
        (None, None, 303, 303, None),
    ],
)
def test_convert_completion_params_warns_about_ignored_token_limits(
    max_tokens: int | None,
    max_completion_tokens: int | None,
    num_predict: int | None,
    expected_num_predict: int,
    expected_warning: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=max_tokens,
        max_completion_tokens=max_completion_tokens,
    )
    provider_kwargs = {} if num_predict is None else {"num_predict": num_predict}

    any_llm_logger = logging.getLogger("any_llm")
    original_propagate = any_llm_logger.propagate
    any_llm_logger.propagate = True
    try:
        with caplog.at_level(logging.WARNING, logger="any_llm"):
            result = OllamaProvider._convert_completion_params(params, **provider_kwargs)
    finally:
        any_llm_logger.propagate = original_propagate

    assert result["num_predict"] == expected_num_predict
    if expected_warning is None:
        assert caplog.text == ""
    else:
        assert expected_warning in caplog.text


@pytest.mark.asyncio
async def test_create_chat_completion_extracts_think_content() -> None:
    """Test that <think> content is correctly extracted into reasoning field."""
    # Create a mock Ollama response with <think> tags in content
    mock_message = Mock(spec=OllamaMessage)
    mock_message.content = "<think>This is my reasoning process</think>This is the actual response"
    mock_message.thinking = None
    mock_message.tool_calls = None
    mock_message.role = "assistant"

    mock_response = Mock(spec=OllamaChatResponse)
    mock_response.message = mock_message
    mock_response.created_at = "2024-01-01T12:00:00.000000Z"
    mock_response.prompt_eval_count = 10
    mock_response.eval_count = 20
    mock_response.model = "llama3.1"
    mock_response.done_reason = "stop"
    mock_response.total_duration = None
    mock_response.load_duration = None
    mock_response.prompt_eval_duration = None
    mock_response.eval_duration = None

    result = _create_chat_completion_from_ollama_response(mock_response)

    assert result.choices[0].message.reasoning is not None
    assert result.choices[0].message.reasoning.content == "This is my reasoning process"

    assert result.choices[0].message.content == "This is the actual response"
    assert result.usage is not None
    assert result.usage.model_extra == {}


@pytest.mark.asyncio
async def test_think_extraction_preserves_content_before_the_tag() -> None:
    mock_message = Mock(spec=OllamaMessage)
    mock_message.content = "Preamble text. <think>my reasoning</think>The answer"
    mock_message.thinking = None
    mock_message.tool_calls = None
    mock_message.role = "assistant"

    mock_response = Mock(spec=OllamaChatResponse)
    mock_response.message = mock_message
    mock_response.created_at = "2024-01-01T12:00:00.000000Z"
    mock_response.prompt_eval_count = 10
    mock_response.eval_count = 20
    mock_response.model = "llama3.1"
    mock_response.done_reason = "stop"
    mock_response.total_duration = None
    mock_response.load_duration = None
    mock_response.prompt_eval_duration = None
    mock_response.eval_duration = None

    result = _create_chat_completion_from_ollama_response(mock_response)

    assert result.choices[0].message.reasoning is not None
    assert result.choices[0].message.reasoning.content == "my reasoning"
    assert result.choices[0].message.content == "Preamble text. The answer"


@pytest.mark.asyncio
async def test_think_extraction_handles_multiple_tagged_blocks() -> None:
    mock_message = Mock(spec=OllamaMessage)
    mock_message.content = "<think>first</think>middle<think>second</think>end"
    mock_message.thinking = None
    mock_message.tool_calls = None
    mock_message.role = "assistant"

    mock_response = Mock(spec=OllamaChatResponse)
    mock_response.message = mock_message
    mock_response.created_at = "2024-01-01T12:00:00.000000Z"
    mock_response.prompt_eval_count = 10
    mock_response.eval_count = 20
    mock_response.model = "llama3.1"
    mock_response.done_reason = "stop"
    mock_response.total_duration = None
    mock_response.load_duration = None
    mock_response.prompt_eval_duration = None
    mock_response.eval_duration = None

    result = _create_chat_completion_from_ollama_response(mock_response)

    assert result.choices[0].message.reasoning is not None
    assert result.choices[0].message.reasoning.content == "first\nsecond"
    assert result.choices[0].message.content == "middleend"
    assert "<think>" not in (result.choices[0].message.content or "")


@pytest.mark.asyncio
async def test_think_extraction_handles_alternate_tag_names() -> None:
    mock_message = Mock(spec=OllamaMessage)
    mock_message.content = "<thinking>alt tag reasoning</thinking>The answer"
    mock_message.thinking = None
    mock_message.tool_calls = None
    mock_message.role = "assistant"

    mock_response = Mock(spec=OllamaChatResponse)
    mock_response.message = mock_message
    mock_response.created_at = "2024-01-01T12:00:00.000000Z"
    mock_response.prompt_eval_count = 10
    mock_response.eval_count = 20
    mock_response.model = "llama3.1"
    mock_response.done_reason = "stop"
    mock_response.total_duration = None
    mock_response.load_duration = None
    mock_response.prompt_eval_duration = None
    mock_response.eval_duration = None

    result = _create_chat_completion_from_ollama_response(mock_response)

    assert result.choices[0].message.reasoning is not None
    assert result.choices[0].message.reasoning.content == "alt tag reasoning"
    assert result.choices[0].message.content == "The answer"


@pytest.mark.asyncio
async def test_think_extraction_leaves_no_reasoning_for_an_empty_block() -> None:
    """An empty block is still a block: the tags have to come off the content, but an empty
    string is not reasoning, so the field stays None rather than carrying "".
    """
    mock_message = Mock(spec=OllamaMessage)
    mock_message.content = "<think></think>The answer"
    mock_message.thinking = None
    mock_message.tool_calls = None
    mock_message.role = "assistant"

    mock_response = Mock(spec=OllamaChatResponse)
    mock_response.message = mock_message
    mock_response.created_at = "2024-01-01T12:00:00.000000Z"
    mock_response.prompt_eval_count = 10
    mock_response.eval_count = 20
    mock_response.model = "llama3.1"
    mock_response.done_reason = "stop"
    mock_response.total_duration = None
    mock_response.load_duration = None
    mock_response.prompt_eval_duration = None
    mock_response.eval_duration = None

    result = _create_chat_completion_from_ollama_response(mock_response)

    assert result.choices[0].message.reasoning is None
    assert result.choices[0].message.content == "The answer"


@pytest.mark.parametrize("native_thinking", [None, "native reasoning"])
def test_think_extraction_keeps_mixed_tags_in_textual_order(native_thinking: str | None) -> None:
    content = "<think>first</think>middle<thinking>second</thinking>end"
    response = OllamaChatResponse(
        model="llama3.1",
        created_at="2024-01-01T12:00:00.000000Z",
        message=OllamaMessage(role="assistant", content=content, thinking=native_thinking),
        done_reason="stop",
        prompt_eval_count=10,
        eval_count=20,
    )

    result = _create_chat_completion_from_ollama_response(response)

    message = result.choices[0].message
    assert message.reasoning is not None
    assert message.reasoning.content == (native_thinking or "first\nsecond")
    assert message.content == (content if native_thinking else "middleend")


def test_create_chat_completion_preserves_timing_details() -> None:
    """Provider timing fields survive normalization as extra usage fields."""
    response = OllamaChatResponse(
        model="llama3.1",
        created_at="2024-01-01T12:00:00.000000Z",
        done=True,
        done_reason="stop",
        total_duration=1_000,
        load_duration=2_000,
        prompt_eval_count=10,
        prompt_eval_duration=3_000,
        eval_count=20,
        eval_duration=4_000,
        message=OllamaMessage(role="assistant", content="Hello"),
    )

    result = _create_chat_completion_from_ollama_response(response)

    assert result.usage is not None
    assert result.usage.model_extra == {
        "total_duration": 1_000,
        "load_duration": 2_000,
        "prompt_eval_duration": 3_000,
        "eval_duration": 4_000,
    }


@pytest.mark.parametrize(("prompt", "completion"), [(0, 0), (0, None), (None, 0)])
def test_streaming_chunk_reports_explicit_zero_usage(prompt: int | None, completion: int | None) -> None:
    chunk = OllamaChatResponse(
        model="llama3.1",
        done=True,
        done_reason="stop",
        prompt_eval_count=prompt,
        eval_count=completion,
        message=OllamaMessage(role="assistant", content=""),
    )
    usage = _create_openai_chunk_from_ollama_chunk(chunk).usage
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (0, 0, 0)


def test_streaming_chunk_without_counts_or_timing_omits_usage() -> None:
    chunk = OllamaChatResponse(
        model="llama3.1",
        done=False,
        message=OllamaMessage(role="assistant", content="Hi"),
    )
    assert _create_openai_chunk_from_ollama_chunk(chunk).usage is None


def test_streaming_chunk_preserves_timing_details() -> None:
    """Streaming usage keeps timing fields, including reported zero values."""
    chunk = OllamaChatResponse(
        model="llama3.1",
        done=True,
        done_reason="stop",
        total_duration=0,
        load_duration=1_000,
        prompt_eval_count=0,
        prompt_eval_duration=2_000,
        eval_count=0,
        eval_duration=3_000,
        message=OllamaMessage(role="assistant", content=""),
    )

    result = _create_openai_chunk_from_ollama_chunk(chunk)

    assert result.usage is not None
    assert result.usage.model_extra == {
        "total_duration": 0,
        "load_duration": 1_000,
        "prompt_eval_duration": 2_000,
        "eval_duration": 3_000,
    }


@pytest.mark.asyncio
async def test_completion_with_dataclass_response_format() -> None:
    """Test that dataclass response_format is converted to JSON schema."""
    from dataclasses import dataclass

    @dataclass
    class TestOutput:
        name: str
        value: int

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="llama3.1",
                    messages=[{"role": "user", "content": "Hello"}],
                    response_format=TestOutput,
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert isinstance(call_kwargs["format"], dict)
            assert "properties" in call_kwargs["format"]
            assert "name" in call_kwargs["format"]["properties"]
            assert "value" in call_kwargs["format"]["properties"]


@pytest.mark.asyncio
async def test_completion_with_json_object_response_format() -> None:
    """Test that OpenAI-style {"type": "json_object"} is translated to Ollama's "json" mode."""
    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="llama3.1",
                    messages=[{"role": "user", "content": "Hello"}],
                    response_format={"type": "json_object"},
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert call_kwargs["format"] == "json"


@pytest.mark.asyncio
async def test_completion_with_json_schema_response_format() -> None:
    """Test that OpenAI-style {"type": "json_schema", ...} has its inner schema extracted."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    response_format = {"type": "json_schema", "json_schema": {"name": "TestOutput", "schema": schema}}

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="llama3.1",
                    messages=[{"role": "user", "content": "Hello"}],
                    response_format=response_format,
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert call_kwargs["format"] == schema


@pytest.mark.asyncio
async def test_completion_with_text_response_format() -> None:
    """Test that OpenAI-style {"type": "text"} disables Ollama's format constraint."""
    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="llama3.1",
                    messages=[{"role": "user", "content": "Hello"}],
                    response_format={"type": "text"},
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert call_kwargs["format"] is None


@pytest.mark.asyncio
async def test_completion_with_raw_schema_response_format() -> None:
    """Test that a raw JSON schema dict (Ollama's native style) is passed through unchanged."""
    response_format = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="llama3.1",
                    messages=[{"role": "user", "content": "Hello"}],
                    response_format=response_format,
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert call_kwargs["format"] == response_format


@pytest.mark.parametrize(
    "response_format",
    [
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"name": "TestOutput"}},
    ],
)
def test_convert_response_format_malformed_json_schema_raises(response_format: dict[str, Any]) -> None:
    """Test that a json_schema response_format missing the inner schema raises a descriptive error."""
    with pytest.raises(ValueError, match=r"must include 'json_schema\.schema'"):
        OllamaProvider._convert_response_format(response_format)


@pytest.mark.asyncio
async def test_streaming_completion_passes_format_top_level() -> None:
    """Test that response_format is converted and passed as a top-level `format` kwarg when streaming."""
    from dataclasses import dataclass

    @dataclass
    class TestOutput:
        name: str

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream())

        result = await provider._acompletion(
            CompletionParams(
                model_id="llama3.1",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=TestOutput,
                stream=True,
            ),
        )
        async for _ in result:  # type: ignore[union-attr]
            pass

        call_kwargs = provider.client.chat.call_args[1]
        assert isinstance(call_kwargs["format"], dict)
        assert "name" in call_kwargs["format"]["properties"]
        assert "format" not in call_kwargs.get("options", {})


@pytest.mark.asyncio
async def test_streaming_completion_translates_json_object_format() -> None:
    """Test that OpenAI-style {"type": "json_object"} is translated to "json" when streaming."""

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream())

        result = await provider._acompletion(
            CompletionParams(
                model_id="llama3.1",
                messages=[{"role": "user", "content": "Hello"}],
                response_format={"type": "json_object"},
                stream=True,
            ),
        )
        async for _ in result:  # type: ignore[union-attr]
            pass

        call_kwargs = provider.client.chat.call_args[1]
        assert call_kwargs["format"] == "json"


@pytest.mark.asyncio
async def test_streaming_completion_passes_tools_top_level() -> None:
    """Test that tools are passed as a top-level kwarg to client.chat(), not inside options."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"location": {"type": "string"}}},
            },
        }
    ]

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream())

        result = await provider._acompletion(
            CompletionParams(
                model_id="llama3.1",
                messages=[{"role": "user", "content": "What's the weather?"}],
                tools=tools,
                stream=True,
            ),
        )
        async for _ in result:  # type: ignore[union-attr]
            pass

        call_kwargs = provider.client.chat.call_args[1]
        assert call_kwargs["tools"] == tools
        assert "tools" not in call_kwargs.get("options", {})


def _make_stream_chunk(
    *,
    tool_name: str | None = None,
    tool_arguments: dict[str, str] | None = None,
    done: bool = False,
    done_reason: str | None = None,
) -> Mock:
    message = Mock(spec=OllamaMessage)
    message.content = None
    message.role = "assistant"
    message.thinking = None
    message.tool_calls = None
    if tool_name is not None:
        func = Mock()
        func.name = tool_name
        func.arguments = tool_arguments or {}
        tool_call = Mock()
        tool_call.function = func
        message.tool_calls = [tool_call]

    chunk = Mock(spec=OllamaChatResponse)
    chunk.message = message
    chunk.created_at = None
    chunk.model = "llama3.1"
    chunk.done = done
    chunk.done_reason = done_reason
    chunk.prompt_eval_count = None
    chunk.eval_count = None
    chunk.total_duration = None
    chunk.load_duration = None
    chunk.prompt_eval_duration = None
    chunk.eval_duration = None
    return chunk


async def _stream(chunks: list[Mock]) -> list[ChatCompletionChunk]:
    async def chunk_iter() -> AsyncIterator[Mock]:
        for chunk in chunks:
            yield chunk

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=chunk_iter())

        result = await provider._acompletion(
            CompletionParams(
                model_id="llama3.1",
                messages=[{"role": "user", "content": "weather in Paris?"}],
                stream=True,
            ),
        )
        return [chunk async for chunk in result]  # type: ignore[union-attr]


async def _stream_finish_reasons(chunks: list[Mock]) -> list[str | None]:
    return [choice.finish_reason for chunk in await _stream(chunks) for choice in chunk.choices]


@pytest.mark.asyncio
async def test_streaming_assigns_distinct_tool_call_indices() -> None:
    """Ollama streams each tool call in its own chunk and the chunk converter
    stamps every tool-call delta with index=0. When a model emits several tool
    calls, a consumer that accumulates streaming deltas by index concatenates
    the arguments of distinct calls into one invalid JSON string. The provider
    must reassign a stream-global, monotonically increasing index so each tool
    call stays in its own slot."""
    streamed = await _stream(
        [
            _make_stream_chunk(tool_name="find", tool_arguments={"query": "diode connected nmos"}),
            _make_stream_chunk(tool_name="find", tool_arguments={"query": "5t nmos ota"}),
            _make_stream_chunk(tool_name="find", tool_arguments={"query": "source follower"}),
            _make_stream_chunk(done=True, done_reason="stop"),
        ]
    )

    indices = [
        tool_call.index for chunk in streamed for choice in chunk.choices for tool_call in choice.delta.tool_calls or []
    ]
    assert indices == [0, 1, 2], f"expected distinct per-call indices, got {indices}"


@pytest.mark.asyncio
async def test_streaming_reports_tool_calls_finish_reason_after_a_tool_call() -> None:
    """Ollama ends a stream that called a tool with done_reason "stop" in a later chunk with no tool calls."""
    finish_reasons = await _stream_finish_reasons(
        [
            _make_stream_chunk(tool_name="get_weather"),
            _make_stream_chunk(done=True, done_reason="stop"),
        ]
    )

    assert finish_reasons == [None, "tool_calls"]


@pytest.mark.asyncio
async def test_streaming_reports_tool_calls_finish_reason_on_the_tool_call_chunk() -> None:
    finish_reasons = await _stream_finish_reasons(
        [_make_stream_chunk(tool_name="get_weather", done=True, done_reason="stop")]
    )

    assert finish_reasons == ["tool_calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        ([_make_stream_chunk(done=True, done_reason="stop")], ["stop"]),
        (
            [_make_stream_chunk(tool_name="get_weather"), _make_stream_chunk(done=True, done_reason="length")],
            [None, "length"],
        ),
    ],
)
async def test_streaming_rewrites_only_a_stop_that_follows_a_tool_call(
    chunks: list[Mock], expected: list[str | None]
) -> None:
    assert await _stream_finish_reasons(chunks) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning_effort", "expected_think"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "high"),
        ("max", "high"),
    ],
)
async def test_reasoning_effort_maps_to_think_level(reasoning_effort: str, expected_think: str) -> None:
    """Test that reasoning_effort is mapped to Ollama's leveled `think` parameter."""
    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="qwen3",
                    messages=[{"role": "user", "content": "Hello"}],
                    reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert call_kwargs["think"] == expected_think
            assert "reasoning_effort" not in call_kwargs.get("options", {})
            assert "think" not in call_kwargs.get("options", {})


@pytest.mark.asyncio
async def test_reasoning_effort_none_disables_think() -> None:
    """Test that reasoning_effort 'none' explicitly disables thinking."""
    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="qwen3",
                    messages=[{"role": "user", "content": "Hello"}],
                    reasoning_effort="none",
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert call_kwargs["think"] is False
            assert "reasoning_effort" not in call_kwargs.get("options", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_effort", ["auto", None])
async def test_reasoning_effort_auto_leaves_think_unset(reasoning_effort: str | None) -> None:
    """Test that 'auto'/None leave `think` unset so Ollama uses its per-model default."""
    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=Mock())

        with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
            await provider._acompletion(
                CompletionParams(
                    model_id="qwen3",
                    messages=[{"role": "user", "content": "Hello"}],
                    reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
                ),
            )

            call_kwargs = provider.client.chat.call_args[1]
            assert call_kwargs["think"] is None
            assert "reasoning_effort" not in call_kwargs.get("options", {})


@pytest.mark.asyncio
async def test_streaming_completion_passes_think_level_top_level() -> None:
    """Test that the leveled `think` is passed as a top-level kwarg to client.chat(), not in options."""

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream())

        result = await provider._acompletion(
            CompletionParams(
                model_id="qwen3",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="medium",
                stream=True,
            ),
        )
        async for _ in result:  # type: ignore[union-attr]
            pass

        call_kwargs = provider.client.chat.call_args[1]
        assert call_kwargs["think"] == "medium"
        assert "think" not in call_kwargs.get("options", {})
        assert "reasoning_effort" not in call_kwargs.get("options", {})


def test_per_request_timeout_is_declared_unsupported() -> None:
    """Ollama only accepts a timeout at client construction, so the base class rejects a per-request one."""
    assert OllamaProvider.TIMEOUT_SUPPORT == "unsupported"


async def _sent_messages(messages: list[dict[str, Any]], stream: bool) -> list[dict[str, Any]]:
    """Run a completion against a mocked client and return the messages it received."""

    params = CompletionParams(model_id="qwen3:0.6b", messages=messages, stream=stream)

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream() if stream else Mock())

        if stream:
            result = await provider._acompletion(params)
            async for _ in result:  # type: ignore[union-attr]
                pass
        else:
            with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
                await provider._acompletion(params)

    sent: list[dict[str, Any]] = provider.client.chat.call_args.kwargs["messages"]
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_tool_history_is_forwarded_in_native_ollama_format(stream: bool) -> None:
    """Ollama takes tool results and assistant tool calls natively.

    Flattening them into assistant text shows the model a transcript of itself answering with
    raw JSON, which smaller models copy instead of emitting a real tool call.
    """
    sent = await _sent_messages(
        [
            {"role": "user", "content": "What's the weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                    }
                ],
            },
            {"role": "tool", "content": "15C and sunny", "tool_call_id": "call_abc"},
        ],
        stream,
    )

    assert sent[1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "get_weather", "arguments": {"location": "Paris"}}}],
    }
    assert sent[2] == {"role": "tool", "content": "15C and sunny", "tool_name": "get_weather"}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_stream", [False, True])
@pytest.mark.parametrize("second_stream", [False, True])
async def test_reasoning_tool_turn_round_trip(first_stream: bool, second_stream: bool) -> None:
    requests: list[dict[str, Any]] = []
    response = {
        "model": "llama3.2",
        "created_at": "2024-09-12T21:17:29.110811Z",
        "message": {
            "role": "assistant",
            "content": "",
            "thinking": "Check the weather",
            "tool_calls": [{"function": {"name": "weather", "arguments": {"city": "Paris"}}}],
        },
        "done": True,
        "done_reason": "stop",
    }

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if body["stream"]:
            return httpx.Response(
                200, content=json.dumps(response) + "\n", headers={"content-type": "application/x-ndjson"}
            )
        return httpx.Response(200, json=response)

    provider = OllamaProvider(api_base="http://ollama.test", transport=httpx.MockTransport(handle))
    try:
        messages: list[Any] = [{"role": "user", "content": "Weather?"}]
        first = await provider.acompletion(model="llama3.2", messages=messages, stream=first_stream)
        if first_stream:
            assert isinstance(first, AsyncIterator)
            accumulator = ChatCompletionAccumulator()
            async for chunk in first:
                accumulator.add(chunk)
            first = accumulator.completion
        assert isinstance(first, ChatCompletion)
        assistant = first.choices[0].message
        assert assistant.reasoning is not None
        assert assistant.reasoning.content == "Check the weather"
        assert assistant.model_dump(exclude_none=True)["reasoning"] == "Check the weather"
        assert assistant.tool_calls
        messages.extend([assistant, {"role": "tool", "tool_call_id": assistant.tool_calls[0].id, "content": "Sunny"}])
        before = deepcopy(messages)
        second = await provider.acompletion(model="llama3.2", messages=messages, stream=second_stream)
        if second_stream:
            assert isinstance(second, AsyncIterator)
            _ = [chunk async for chunk in second]
        assert messages == before
        assert requests[1]["messages"] == [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "thinking": "Check the weather",
                "tool_calls": [{"function": {"name": "weather", "arguments": {"city": "Paris"}}}],
            },
            {"role": "tool", "content": "Sunny", "tool_name": "weather"},
        ]
    finally:
        await provider.client._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_name", ["explicit_tool", "", None])
async def test_assistant_history_preserves_native_fields(stream: bool, tool_name: str | None) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "Answer", "reasoning": {"content": "inferred"}},
        {
            "role": "assistant",
            "thinking": "explicit",
            "reasoning": "inferred",
            "images": ["aW1hZ2U="],
            "tool_calls": [{"id": "call_1", "function": {"name": "weather", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_name": tool_name, "tool_call_id": "call_1", "content": "Sunny"},
    ]
    before = deepcopy(messages)
    sent = await _sent_messages(messages, stream)
    assert sent[0] == {"role": "assistant", "content": "Answer", "thinking": "inferred"}
    assert sent[1] == {
        "role": "assistant",
        "content": "",
        "thinking": "explicit",
        "images": ["aW1hZ2U="],
        "tool_calls": [{"function": {"name": "weather", "arguments": {}}}],
    }
    assert sent[2] == {"role": "tool", "tool_name": tool_name, "content": "Sunny"}
    assert messages == before


@pytest.mark.asyncio
async def test_assistant_message_without_tool_calls_is_left_untouched() -> None:
    """An empty tool_calls list must not leak into the assistant's content."""
    sent = await _sent_messages(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "tool_calls": []},
            {"role": "user", "content": "How are you?"},
        ],
        stream=False,
    )

    assert sent[1]["content"] == "Hello!"


@pytest.mark.asyncio
async def test_tool_message_name_falls_back_to_explicit_name_field() -> None:
    """Clients that label the tool result directly should not need the matching assistant turn."""
    sent = await _sent_messages(
        [
            {"role": "user", "content": "What time is it?"},
            {"role": "tool", "content": "12:30", "tool_call_id": "call_missing", "name": "get_time"},
        ],
        stream=False,
    )

    assert sent[1] == {"role": "tool", "content": "12:30", "tool_name": "get_time"}


@pytest.mark.asyncio
async def test_tool_message_without_a_resolvable_name_omits_tool_name() -> None:
    sent = await _sent_messages(
        [
            {"role": "user", "content": "What time is it?"},
            {"role": "tool", "content": "12:30", "tool_call_id": "call_unknown"},
        ],
        stream=False,
    )

    assert sent[1] == {"role": "tool", "content": "12:30"}


@pytest.mark.asyncio
async def test_tool_message_content_parts_are_flattened_to_text() -> None:
    """OpenAI allows a tool result as content parts, which Ollama rejects as a non-string content."""
    sent = await _sent_messages(
        [
            {"role": "user", "content": "What time is it?"},
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "text", "text": "12:30"}],
                "name": "get_time",
            },
        ],
        stream=False,
    )

    assert sent[1] == {"role": "tool", "content": "12:30", "tool_name": "get_time"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Be brief."}]},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Be brief."}],
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}],
        },
    ],
    ids=["system", "assistant", "assistant_with_tool_calls"],
)
async def test_non_user_content_parts_are_flattened_to_text(message: dict[str, Any]) -> None:
    sent = await _sent_messages([message, {"role": "user", "content": "Hi"}], stream=False)

    assert sent[0]["content"] == "Be brief."


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_data_url_image_is_sent_as_base64(stream: bool) -> None:
    sent = await _sent_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
            }
        ],
        stream,
    )

    assert sent[0] == {"role": "user", "content": "Describe the image.", "images": [b"\x89PNG\r\n\x1a\n"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_tool_result_image_is_sent_with_the_tool_message(stream: bool) -> None:
    """Ollama reads `images` on tool messages too, so a screenshot a tool returns must reach the model."""
    sent = await _sent_messages(
        [
            {"role": "user", "content": "Take a screenshot."},
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "screenshot",
                "content": [
                    {"type": "text", "text": "screenshot attached"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
            },
        ],
        stream,
    )

    assert sent[1] == {
        "role": "tool",
        "content": "screenshot attached",
        "tool_name": "screenshot",
        "images": [b"\x89PNG\r\n\x1a\n"],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_assistant_tool_call_message_image_is_sent_as_base64(stream: bool) -> None:
    sent = await _sent_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking the image."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}
                ],
            }
        ],
        stream,
    )

    assert sent[0]["images"] == [b"\x89PNG\r\n\x1a\n"]


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "tool"])
async def test_image_payload_naming_a_local_file_is_sent_as_given(
    role: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Ollama SDK sends the contents of any image string that names an existing file, so a request could leak it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "AAAA").write_bytes(b"local file contents")
    sent_images: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent_images.extend(image for m in json.loads(request.content)["messages"] for image in m.get("images") or [])
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "created_at": "2024-09-12T21:17:29.110811Z",
                "message": {"role": "assistant", "content": ""},
                "done": True,
            },
        )

    message: dict[str, Any] = {
        "role": role,
        "content": [
            {"type": "text", "text": "Describe the image."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }
    if role == "tool":
        message["tool_call_id"] = "call_1"

    provider = OllamaProvider(api_base="http://ollama.test", transport=httpx.MockTransport(handle))
    try:
        await provider.acompletion(model="llama3.2", messages=[message])
    finally:
        await provider.client._client.aclose()

    assert sent_images == ["AAAA"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("role", ["user", "tool", "system", "assistant"])
@pytest.mark.parametrize(
    "part",
    [
        {"type": "file", "file": {"filename": "cv.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}},
        {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}},
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
        {"type": "image_url", "image_url": {"url": "data:image/png,AAAA"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,/etc/hosts"}},
        "text",
        {"type": "text", "text": None},
        {"type": "image_url", "image_url": "data:image/png;base64,AAAA"},
        {"type": "image_url", "image_url": {"url": None}},
    ],
    ids=[
        "pdf-file",
        "url-image",
        "audio",
        "empty-data-uri",
        "non-base64-data-uri",
        "invalid-base64-payload",
        "non-object-part",
        "non-string-text",
        "non-object-image-url",
        "non-string-url",
    ],
)
async def test_content_ollama_cannot_send_is_refused(part: Any, role: str, stream: bool) -> None:
    """Ollama takes text and base64 images only, so dropping anything else answers as if nothing was attached."""
    message: dict[str, Any] = {"role": role, "content": [{"type": "text", "text": "What is in the attachment?"}, part]}
    if role == "tool":
        message["tool_call_id"] = "call_1"

    with pytest.raises(InvalidRequestError):
        await _sent_messages([message], stream)


@pytest.mark.asyncio
@pytest.mark.parametrize("assistant_message", [{"role": "assistant"}, {"role": "assistant", "content": None}])
async def test_missing_or_null_content_is_normalized(assistant_message: dict[str, Any]) -> None:
    """`model_dump(exclude_none=True)` drops `content`, which used to raise on the tool-call path."""
    sent = await _sent_messages(
        [
            {"role": "user", "content": "What time is it?"},
            {
                **assistant_message,
                "tool_calls": [{"id": "call_1", "function": {"name": "get_time", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1"},
        ],
        stream=False,
    )

    assert sent[1]["content"] == ""
    assert sent[2] == {"role": "tool", "content": "", "tool_name": "get_time"}


@pytest.mark.asyncio
async def test_message_without_content_is_sent_without_it() -> None:
    sent = await _sent_messages([{"role": "assistant"}, {"role": "user", "content": "Hi"}], stream=False)

    assert sent[0] == {"role": "assistant"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"location": "Paris"}', {"location": "Paris"}),
        ({"location": "Paris"}, {"location": "Paris"}),
        ("", {}),
        ("  ", {}),
        (None, {}),
    ],
)
async def test_tool_call_arguments_are_converted_to_a_mapping(arguments: Any, expected: dict[str, Any]) -> None:
    """Ollama takes arguments as a mapping, while OpenAI serializes them to a JSON string."""
    sent = await _sent_messages(
        [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": arguments}}],
            },
        ],
        stream=False,
    )

    assert sent[1]["tool_calls"] == [{"function": {"name": "get_weather", "arguments": expected}}]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("reason_fields", "expected"),
    [
        ({}, "stop"),
        ({"done_reason": None}, "stop"),
        ({"done_reason": "load"}, "stop"),
        ({"done_reason": "unload"}, "stop"),
        ({"done_reason": "stop"}, "stop"),
        ({"done_reason": "length"}, "length"),
        ({"done_reason": "future_reason"}, "stop"),
        ({"done_reason": "tool_calls"}, "tool_calls"),
        ({"done_reason": "content_filter"}, "content_filter"),
        ({"done_reason": "function_call"}, "function_call"),
    ],
)
async def test_completion_normalizes_sdk_done_reason(
    stream: bool, reason_fields: dict[str, str | None], expected: str
) -> None:
    """Exercise JSON and NDJSON decoding through the real Ollama SDK and provider."""
    terminal = {
        "model": "llama3.2",
        "created_at": "2024-09-12T21:17:29.110811Z",
        "message": {"role": "assistant", "content": ""},
        "done": True,
        **reason_fields,
    }

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        assert json.loads(request.content)["stream"] is stream
        if stream:
            partial = {**terminal, "done": False, "message": {"role": "assistant", "content": "Hello"}}
            partial.pop("done_reason", None)
            return httpx.Response(
                200,
                content="\n".join(json.dumps(item) for item in [partial, terminal]) + "\n",
                headers={"content-type": "application/x-ndjson"},
            )
        return httpx.Response(200, json=terminal)

    provider = OllamaProvider(api_base="http://ollama.test", transport=httpx.MockTransport(handle))
    try:
        result = await provider.acompletion(
            model="llama3.2", messages=[{"role": "user", "content": "Hello"}], stream=stream
        )
        if stream:
            assert isinstance(result, AsyncIterator)
            chunks = [chunk async for chunk in result]
            assert len(chunks) == 2
            assert chunks[0].choices[0].delta.content == "Hello"
            assert chunks[0].choices[0].finish_reason is None
            assert chunks[1].choices[0].delta.content == ""
            assert chunks[1].choices[0].finish_reason == expected
        else:
            assert isinstance(result, ChatCompletion)
            assert result.choices[0].message.content == ""
            assert result.choices[0].finish_reason == expected
    finally:
        await provider.client._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("has_partial_chunk", [False, True])
async def test_streaming_completion_raises_if_ollama_never_reports_done(has_partial_chunk: bool) -> None:
    partial = {
        "model": "llama3.2",
        "message": {"role": "assistant", "content": "Half an answer"},
        "done": False,
    }

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            content=json.dumps(partial) + "\n" if has_partial_chunk else "",
            headers={"content-type": "application/x-ndjson"},
        )

    provider = OllamaProvider(api_base="http://ollama.test", transport=httpx.MockTransport(handle))
    try:
        stream = await provider.acompletion(
            model="llama3.2", messages=[{"role": "user", "content": "Hello"}], stream=True
        )
        assert isinstance(stream, AsyncIterator)
        if has_partial_chunk:
            chunk = await anext(stream)
            assert chunk.choices[0].delta.content == "Half an answer"
            assert chunk.choices[0].finish_reason is None
        with pytest.raises(ProviderError, match="before Ollama sent done=true"):
            await anext(stream)
    finally:
        await provider.client._client.aclose()


def test_sync_streaming_completion_raises_if_ollama_never_reports_done() -> None:
    async def chunk_iter() -> AsyncIterator[Mock]:
        yield _make_stream_chunk()

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=chunk_iter())

        stream = provider.completion(model="llama3.1", messages=[{"role": "user", "content": "Hello"}], stream=True)
        assert isinstance(stream, Iterator)
        first = next(stream)
        assert first.choices[0].finish_reason is None
        with pytest.raises(ProviderError, match="before Ollama sent done=true"):
            next(stream)


@pytest.mark.parametrize("done_reason", [None, "load", "unload", "stop", "length"])
def test_completion_normalization_preserves_tool_call_precedence(done_reason: str | None) -> None:
    response = OllamaChatResponse(
        model="llama3.2",
        created_at="2024-09-12T21:17:29.110811Z",
        done=True,
        done_reason=done_reason,
        message=OllamaMessage(
            role="assistant",
            content="",
            tool_calls=[
                OllamaMessage.ToolCall(
                    function=OllamaMessage.ToolCall.Function(name="get_weather", arguments={"city": "Paris"})
                )
            ],
        ),
    )
    completion = _create_chat_completion_from_ollama_response(response)
    assert completion.choices[0].finish_reason == "tool_calls"
    calls = completion.choices[0].message.tool_calls
    assert calls is not None
    assert calls[0].type == "function"
    assert calls[0].function.name == "get_weather"
    assert json.loads(calls[0].function.arguments) == {"city": "Paris"}


def test_convert_completion_params_omits_num_ctx_when_unset() -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
    )
    converted = OllamaProvider._convert_completion_params(params)
    assert "num_ctx" not in converted


def test_convert_completion_params_omits_explicit_none_num_ctx() -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
    )
    converted = OllamaProvider._convert_completion_params(params, num_ctx=None)
    assert "num_ctx" not in converted


def test_convert_completion_params_keeps_explicit_num_ctx() -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
    )
    converted = OllamaProvider._convert_completion_params(params, num_ctx=8192)
    assert converted["num_ctx"] == 8192


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_omits_num_ctx_when_unset(stream: bool) -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
        stream=stream,
    )

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream() if stream else Mock())

        if stream:
            result = await provider._acompletion(params)
            async for _ in result:  # type: ignore[union-attr]
                pass
        else:
            with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
                await provider._acompletion(params)

        options = provider.client.chat.call_args.kwargs["options"]

    assert "num_ctx" not in options


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_passes_explicit_num_ctx(stream: bool) -> None:
    params = CompletionParams(
        model_id="llama3.1",
        messages=[{"role": "user", "content": "Hello"}],
        stream=stream,
    )

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()
        provider.client.chat = AsyncMock(return_value=_completed_stream() if stream else Mock())

        if stream:
            result = await provider._acompletion(params, num_ctx=4096)
            async for _ in result:  # type: ignore[union-attr]
                pass
        else:
            with patch.object(OllamaProvider, "_convert_completion_response", return_value=Mock()):
                await provider._acompletion(params, num_ctx=4096)

        options = provider.client.chat.call_args.kwargs["options"]

    assert options["num_ctx"] == 4096


@pytest.mark.parametrize(
    "created_at",
    [
        "2024-01-01T12:00:00Z",
        "2024-01-01T12:00:00.123456789Z",
        "2024-01-01T14:00:00+02:00",
        "2024-01-01T14:00:00.123456789+02:00",
        "2024-01-01T06:30:00.123456-05:30",
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_ollama_created_at_accepts_rfc3339_timestamps(created_at: str, stream: bool) -> None:
    response = OllamaChatResponse(
        model="llama3.1",
        created_at=created_at,
        message=OllamaMessage(role="assistant", content="Hello"),
        done=True,
        done_reason="stop",
    )
    result = (
        _create_openai_chunk_from_ollama_chunk(response)
        if stream
        else _create_chat_completion_from_ollama_response(response)
    )
    assert result.created == 1704110400


@pytest.fixture
def non_utc_local_timezone() -> Iterator[None]:
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is unavailable on this platform")
    original = os.environ.get("TZ")
    # A POSIX rule string needs no tz database on the host.
    os.environ["TZ"] = "EST+05"
    time.tzset()
    yield
    if original is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = original
    time.tzset()


@pytest.mark.usefixtures("non_utc_local_timezone")
@pytest.mark.parametrize("stream", [False, True])
def test_ollama_created_at_without_offset_is_read_as_utc(stream: bool) -> None:
    response = OllamaChatResponse(
        model="llama3.1",
        created_at="2024-01-01T12:00:00.123456",
        message=OllamaMessage(role="assistant", content="Hello"),
        done=True,
        done_reason="stop",
    )
    result = (
        _create_openai_chunk_from_ollama_chunk(response)
        if stream
        else _create_chat_completion_from_ollama_response(response)
    )
    assert result.created == 1704110400


@pytest.mark.parametrize("stream", [False, True])
def test_ollama_created_at_invalid_raises(stream: bool) -> None:
    response = OllamaChatResponse(
        model="llama3.1",
        created_at="not-a-timestamp",
        message=OllamaMessage(role="assistant", content="Hello"),
        done=True,
        done_reason="stop",
    )
    converter = _create_openai_chunk_from_ollama_chunk if stream else _create_chat_completion_from_ollama_response
    with pytest.raises(ValueError, match="Invalid isoformat string"):
        converter(response)


@pytest.mark.asyncio
async def test_streamed_chunks_share_one_id() -> None:
    """OpenAI clients group a stream by id, so every chunk must reuse the stream's id."""

    def _stream() -> AsyncIterator[OllamaChatResponse]:
        async def _gen() -> AsyncIterator[OllamaChatResponse]:
            for text in ("one", " two", " three"):
                yield OllamaChatResponse(
                    model="llama3.1",
                    message=OllamaMessage(role="assistant", content=text),
                    done=False,
                )
            yield OllamaChatResponse(
                model="llama3.1",
                message=OllamaMessage(role="assistant", content=""),
                done=True,
                done_reason="stop",
            )

        return _gen()

    with patch.object(OllamaProvider, "_init_client"):
        provider = OllamaProvider(api_key=None)
        provider.client = Mock()

        provider.client.chat = AsyncMock(return_value=_stream())
        first = [
            chunk
            async for chunk in provider._stream_completion_async("qwen2.5:3b", [{"role": "user", "content": "hi"}])
        ]
        provider.client.chat = AsyncMock(return_value=_stream())
        second = [
            chunk
            async for chunk in provider._stream_completion_async("qwen2.5:3b", [{"role": "user", "content": "hi"}])
        ]

    assert len(first) == 4
    assert len({chunk.id for chunk in first}) == 1
    assert first[0].id.startswith("chatcmpl-")
    # Separate completions keep separate ids.
    assert second[0].id != first[0].id
