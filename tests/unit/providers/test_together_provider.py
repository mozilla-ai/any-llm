import json
from collections.abc import AsyncIterator
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from together.types.chat import ChatCompletionChunk as TogetherChatCompletionChunk
from together.types.chat.chat_completion_usage import ChatCompletionUsage as TogetherChatCompletionUsage

from any_llm.exceptions import ProviderError, UnsupportedParameterError
from any_llm.providers.together.utils import (
    _convert_together_response_to_chat_completion,
    _create_openai_chunk_from_together_chunk,
)
from any_llm.types.completion import ChatCompletionChunk, CompletionParams, Usage
from any_llm.types.model import Model


def make_together_chunk(
    content: str | None = None,
    role: str = "assistant",
    reasoning: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str = "stop",
    usage: dict[str, Any] | None = None,
) -> Mock:
    """Create a mock TogetherChatCompletionChunk for testing."""
    delta_mock = Mock()
    delta_mock.content = content
    delta_mock.role = role
    delta_mock.reasoning = reasoning
    delta_mock.reasoning_content = reasoning_content
    delta_mock.tool_calls = tool_calls

    choice_mock = Mock()
    choice_mock.delta = delta_mock
    choice_mock.index = 0
    choice_mock.finish_reason = finish_reason

    usage_model = TogetherChatCompletionUsage.model_validate(usage) if usage else None

    together_chunk = Mock(spec=TogetherChatCompletionChunk)
    together_chunk.choices = [choice_mock]
    together_chunk.id = "test-id"
    together_chunk.created = int(datetime.now().timestamp())
    together_chunk.model = "test-model"
    together_chunk.usage = usage_model

    return together_chunk


def test_create_openai_chunk_handles_empty_choices() -> None:
    together_chunk = Mock(spec=TogetherChatCompletionChunk)
    together_chunk.choices = None
    together_chunk.id = "test-id"
    together_chunk.created = int(datetime.now().timestamp())
    together_chunk.model = "test-model"
    together_chunk.usage = None

    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert isinstance(result, ChatCompletionChunk)
    assert result.choices == []
    assert result.id == "test-id"
    assert result.model == "test-model"

    together_chunk.choices = []
    result = _create_openai_chunk_from_together_chunk(together_chunk)
    assert result.choices == []


def test_create_openai_chunk_handles_missing_delta() -> None:
    """Test that the function handles choices with None delta gracefully."""
    choice_mock = Mock()
    choice_mock.delta = None
    choice_mock.index = 0
    choice_mock.finish_reason = "stop"

    together_chunk = Mock(spec=TogetherChatCompletionChunk)
    together_chunk.choices = [choice_mock]
    together_chunk.id = "test-id"
    together_chunk.created = int(datetime.now().timestamp())
    together_chunk.model = "test-model"
    together_chunk.usage = None

    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert len(result.choices) == 1
    assert result.choices[0].delta.content is None
    assert result.choices[0].delta.role is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_effort", ["auto", "none"])
async def test_reasoning_effort_filtered_out(reasoning_effort: str) -> None:
    """Test that reasoning_effort 'auto' and 'none' are filtered from Together API calls."""
    from any_llm.providers.together.together import TogetherProvider

    with (
        patch("together.AsyncTogether") as mock_together,
        patch.object(TogetherProvider, "_convert_completion_response", return_value=Mock()),
    ):
        mock_client = Mock()
        mock_together.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(return_value=Mock())

        provider = TogetherProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            ),
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert "reasoning_effort" not in call_kwargs


def test_create_openai_chunk_with_tool_calls_dict_format() -> None:
    """Test handling tool calls in dict format."""
    tool_call_dict = {
        "id": "call-123",
        "index": 0,
        "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
    }

    together_chunk = make_together_chunk(tool_calls=[tool_call_dict], finish_reason="tool_calls")
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert len(result.choices) == 1
    assert result.choices[0].delta.tool_calls is not None
    assert len(result.choices[0].delta.tool_calls) == 1
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.id == "call-123"
    assert tool_call.index == 0
    assert tool_call.function is not None
    assert tool_call.function.name == "get_weather"
    assert tool_call.function.arguments == '{"location": "Paris"}'


def test_create_openai_chunk_with_tool_calls_object_format() -> None:
    """Test handling tool calls in object format."""
    func_mock = Mock()
    func_mock.name = "search"
    func_mock.arguments = '{"query": "test"}'

    tool_call_mock = Mock()
    tool_call_mock.id = "call-456"
    tool_call_mock.index = 0
    tool_call_mock.function = func_mock

    together_chunk = make_together_chunk(tool_calls=[tool_call_mock], finish_reason="tool_calls")
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.choices[0].delta.tool_calls is not None
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.id == "call-456"
    assert tool_call.function is not None
    assert tool_call.function.name == "search"
    assert tool_call.function.arguments == '{"query": "test"}'


def test_create_openai_chunk_with_tool_calls_missing_id() -> None:
    """A delta without an id keeps it absent, so a client joins it to its call by index."""
    tool_call_dict = {
        "index": 0,
        "function": {"arguments": "{}"},
    }

    together_chunk = make_together_chunk(tool_calls=[tool_call_dict], finish_reason="tool_calls")
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.choices[0].delta.tool_calls is not None
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.id is None
    assert tool_call.type is None
    assert tool_call.function is not None
    assert tool_call.function.name is None
    assert tool_call.function.arguments == "{}"


def test_create_openai_chunk_streamed_tool_call_keeps_one_id() -> None:
    """Together's argument deltas carry no id or name; none is invented for them."""
    first = make_together_chunk(
        tool_calls=[{"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather"}}],
        finish_reason=None,  # type: ignore[arg-type]
    )
    rest = [
        make_together_chunk(tool_calls=[{"index": 0, "function": {"arguments": part}}], finish_reason=None)  # type: ignore[arg-type]
        for part in ("{", '"location":"Paris"}')
    ]

    deltas = [
        call
        for chunk in (first, *rest)
        for call in _create_openai_chunk_from_together_chunk(chunk).choices[0].delta.tool_calls or []
    ]

    assert [call.id for call in deltas] == ["call_1", None, None]
    assert [call.function.name for call in deltas if call.function] == ["get_weather", None, None]
    assert "".join(call.function.arguments or "" for call in deltas if call.function) == '{"location":"Paris"}'


def test_create_openai_chunk_with_tool_calls_object_missing_function() -> None:
    """Test handling tool calls object without function attribute."""
    tool_call_mock = Mock()
    tool_call_mock.id = None
    tool_call_mock.index = 0
    tool_call_mock.function = None

    together_chunk = make_together_chunk(tool_calls=[tool_call_mock], finish_reason="tool_calls")
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.choices[0].delta.tool_calls is not None
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.function is not None
    assert tool_call.function.name is None
    assert tool_call.function.arguments is None


def test_create_openai_chunk_with_reasoning() -> None:
    """Test handling reasoning content."""
    together_chunk = make_together_chunk(content="The answer is 42", reasoning="Let me think about this...")
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.choices[0].delta.content == "The answer is 42"
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "Let me think about this..."


def test_create_openai_chunk_reads_reasoning_content() -> None:
    together_chunk = make_together_chunk(content=None, reasoning_content="Let me think about this...")
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "Let me think about this..."


def test_create_openai_chunk_prefers_reasoning_over_reasoning_content() -> None:
    together_chunk = make_together_chunk(content=None, reasoning="from reasoning", reasoning_content="from content")
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "from reasoning"


def test_create_openai_chunk_with_usage() -> None:
    """Test handling usage metadata."""
    together_chunk = make_together_chunk(
        content="Hello",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.total_tokens == 15


def test_create_openai_chunk_keeps_usage_details() -> None:
    """Together reports cache hits and reasoning tokens as extras its SDK model does not declare."""
    together_chunk = make_together_chunk(
        content=None,
        usage={
            "prompt_tokens": 10439,
            "completion_tokens": 5,
            "total_tokens": 10444,
            "prompt_tokens_details": {"cached_tokens": 10368},
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    )
    result = _create_openai_chunk_from_together_chunk(together_chunk)

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 10368
    assert result.usage.completion_tokens_details is not None
    assert result.usage.completion_tokens_details.reasoning_tokens == 5


def test_convert_response_keeps_usage_details() -> None:
    result = _convert_together_response_to_chat_completion(
        {
            "id": "resp-1",
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 10439,
                "completion_tokens": 5,
                "total_tokens": 10444,
                "prompt_tokens_details": {"cached_tokens": 10368},
                "completion_tokens_details": {"reasoning_tokens": 5},
            },
        },
        "deepseek-ai/DeepSeek-V4.1-Flash",
    )

    assert result.usage is not None
    assert result.usage.prompt_tokens == 10439
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 10368
    assert result.usage.completion_tokens_details is not None
    assert result.usage.completion_tokens_details.reasoning_tokens == 5


def test_convert_response_reads_top_level_cached_tokens() -> None:
    result = _convert_together_response_to_chat_completion(
        {"usage": {"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101, "cached_tokens": 64}},
        "model",
    )

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 64


def test_convert_response_reads_top_level_cached_tokens_when_nested_is_null() -> None:
    result = _convert_together_response_to_chat_completion(
        {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 1,
                "total_tokens": 101,
                "prompt_tokens_details": {"cached_tokens": None},
                "cached_tokens": 64,
            }
        },
        "model",
    )

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 64


def test_convert_response_without_usage_details() -> None:
    result = _convert_together_response_to_chat_completion(
        {"usage": {"prompt_tokens": 3, "completion_tokens": None, "total_tokens": 3}},
        "model",
    )

    assert result.usage is not None
    assert result.usage.completion_tokens == 0
    assert result.usage.prompt_tokens_details is None
    assert result.usage.completion_tokens_details is None


def test_convert_completion_params_sends_stream_options_in_extra_body() -> None:
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(
        model_id="model",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    result = TogetherProvider._convert_completion_params(params, extra_body={"other": 1})

    assert "stream_options" not in result
    assert result["extra_body"] == {"other": 1, "stream_options": {"include_usage": True}}


@pytest.mark.parametrize(("stop", "expected"), [("END", ["END"]), (["END", "STOP"], ["END", "STOP"])])
def test_convert_completion_params_sends_stop_as_a_list(stop: str | list[str], expected: list[str]) -> None:
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(model_id="test-model", messages=[{"role": "user", "content": "Hello"}], stop=stop)

    assert TogetherProvider._convert_completion_params(params)["stop"] == expected


def test_convert_completion_params_drops_stream_options_when_not_streaming() -> None:
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(
        model_id="model",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
        stream_options={"include_usage": True},
    )
    result = TogetherProvider._convert_completion_params(params)

    assert "stream_options" not in result
    assert "extra_body" not in result


def test_convert_completion_params_with_pydantic_response_format() -> None:
    """Test that a Pydantic model is sent as Together's nested json_schema shape."""
    from pydantic import BaseModel

    from any_llm.providers.together.together import TogetherProvider

    class TestSchema(BaseModel):
        name: str
        value: int

    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=TestSchema,
    )

    result = TogetherProvider._convert_completion_params(params)

    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "TestSchema", "schema": TestSchema.model_json_schema()},
    }
    schema = result["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["value"]["type"] == "integer"


def test_convert_completion_params_with_dataclass_response_format() -> None:
    """Test that a dataclass is sent as Together's nested json_schema shape."""
    from dataclasses import dataclass

    from any_llm.providers.together.together import TogetherProvider
    from any_llm.utils.structured_output import get_json_schema

    @dataclass
    class TestSchema:
        name: str
        value: int

    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=TestSchema,
    )

    result = TogetherProvider._convert_completion_params(params)

    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "TestSchema", "schema": get_json_schema(TestSchema)},
    }
    assert "name" in result["response_format"]["json_schema"]["schema"]["properties"]
    assert "value" in result["response_format"]["json_schema"]["schema"]["properties"]


def test_convert_completion_params_with_dict_json_schema_response_format() -> None:
    """Test that an OpenAI-style dict reaches Together unflattened, keeping every field."""
    from any_llm.providers.together.together import TogetherProvider

    openai_json_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "StructuredOutput",
            "description": "An answer with a confidence score",
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["answer", "confidence"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }

    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=openai_json_schema,
    )

    result = TogetherProvider._convert_completion_params(params)

    assert result["response_format"] == openai_json_schema


def test_convert_completion_params_dict_json_schema_without_name_gets_default() -> None:
    """Together rejects a json_schema payload with no name, so one is filled in."""
    from any_llm.providers.together.together import TogetherProvider

    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}

    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format={"type": "json_schema", "json_schema": {"schema": schema}},
    )

    result = TogetherProvider._convert_completion_params(params)

    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response_schema", "schema": schema},
    }


def test_convert_completion_params_dict_json_schema_with_bare_schema() -> None:
    """A bare schema, under json_schema or beside it, is wrapped into the documented shape."""
    from any_llm.providers.together.together import TogetherProvider

    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    expected = {"type": "json_schema", "json_schema": {"name": "response_schema", "schema": schema}}

    for response_format in (
        {"type": "json_schema", "json_schema": schema},
        {"type": "json_schema", "schema": schema},
    ):
        params = CompletionParams(
            model_id="test-model",
            messages=[{"role": "user", "content": "Hello"}],
            response_format=response_format,
        )

        assert TogetherProvider._convert_completion_params(params)["response_format"] == expected


def test_convert_completion_params_dict_json_schema_bare_schema_keeps_metadata() -> None:
    """Metadata left beside a bare schema survives the wrap instead of being dropped."""
    from any_llm.providers.together.together import TogetherProvider

    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    expected = {
        "type": "json_schema",
        "json_schema": {"name": "City", "description": "A city", "strict": True, "schema": schema},
    }

    for response_format in (
        {"type": "json_schema", "name": "City", "description": "A city", "strict": True, "schema": schema},
        {
            "type": "json_schema",
            "json_schema": {"name": "City", "description": "A city", "strict": True},
            "schema": schema,
        },
    ):
        params = CompletionParams(
            model_id="test-model",
            messages=[{"role": "user", "content": "Hello"}],
            response_format=response_format,
        )

        assert TogetherProvider._convert_completion_params(params)["response_format"] == expected


def test_convert_completion_params_dict_json_schema_empty_payload() -> None:
    """A json_schema type with nothing to send still produces a well formed payload."""
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format={"type": "json_schema"},
    )

    result = TogetherProvider._convert_completion_params(params)

    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response_schema", "schema": {}},
    }


def test_convert_completion_params_with_dict_json_object_response_format() -> None:
    """Test that dict response_format with json_object type is passed through."""
    from any_llm.providers.together.together import TogetherProvider

    json_object_format = {"type": "json_object"}

    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=json_object_format,
    )

    result = TogetherProvider._convert_completion_params(params)

    assert result["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_acompletion_sends_nested_json_schema_to_client() -> None:
    """Test that the nested json_schema shape is what actually reaches the Together client."""
    from pydantic import BaseModel

    from any_llm.providers.together.together import TogetherProvider

    class TestSchema(BaseModel):
        city_name: str

    with (
        patch("together.AsyncTogether") as mock_together,
        patch.object(TogetherProvider, "_convert_completion_response", return_value=Mock()),
    ):
        mock_client = Mock()
        mock_together.return_value = mock_client
        mock_client.chat.completions.create = AsyncMock(return_value=Mock())

        provider = TogetherProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=TestSchema,
            ),
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "TestSchema", "schema": TestSchema.model_json_schema()},
        }


def test_convert_completion_params_without_response_format() -> None:
    """Test that params without response_format work correctly."""
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
    )

    result = TogetherProvider._convert_completion_params(params)

    assert "response_format" not in result


def test_together_convert_models_list_maps_to_openai_model() -> None:
    from any_llm.providers.together.together import TogetherProvider

    response = [
        {
            "id": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "object": "model",
            "created": 1735689600,
            "organization": "meta-llama",
            "type": "chat",
            "context_length": 131072,
        }
    ]

    result = TogetherProvider._convert_list_models_response(response)

    assert len(result) == 1
    assert isinstance(result[0], Model)
    assert result[0].id == "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    assert result[0].object == "model"
    assert result[0].created == 1735689600
    assert result[0].owned_by == "meta-llama"
    assert result[0].model_extra is not None
    assert result[0].model_extra["type"] == "chat"
    assert result[0].model_extra["context_length"] == 131072
    assert result[0].context_window == 131072


def test_together_convert_models_list_fills_missing_fields() -> None:
    from any_llm.providers.together.together import TogetherProvider

    response = [{"id": "deepseek-ai/DeepSeek-V3", "created": None, "object": None, "organization": None}]

    result = TogetherProvider._convert_list_models_response(response)

    assert len(result) == 1
    assert result[0].id == "deepseek-ai/DeepSeek-V3"
    assert result[0].object == "model"
    assert result[0].created == 0
    assert result[0].owned_by == "together"


def make_list_models_provider(requests: list[httpx.Request]) -> Any:
    from any_llm.providers.together.together import TogetherProvider

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json=[
                {
                    "id": "Qwen/Qwen2.5-72B-Instruct-Turbo",
                    "object": "model",
                    "created": 1735689600,
                    "organization": "Qwen",
                }
            ],
        )

    return TogetherProvider(
        api_key="test-api-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


@pytest.mark.asyncio
async def test_together_list_models_reads_the_serverless_catalog() -> None:
    requests: list[httpx.Request] = []
    provider = make_list_models_provider(requests)

    result = await provider.alist_models()

    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url == "https://api.together.ai/v1/models"
    assert len(result) == 1
    assert isinstance(result[0], Model)
    assert result[0].id == "Qwen/Qwen2.5-72B-Instruct-Turbo"
    assert result[0].owned_by == "Qwen"


@pytest.mark.asyncio
async def test_together_list_models_sends_kwargs_as_query_and_request_options() -> None:
    requests: list[httpx.Request] = []
    provider = make_list_models_provider(requests)

    await provider.alist_models(dedicated=True, extra_headers={"X-Trace": "abc"}, timeout=5.0)

    assert requests[0].url.params["dedicated"] == "true"
    assert requests[0].headers["X-Trace"] == "abc"
    assert requests[0].extensions["timeout"]["read"] == 5.0


@pytest.mark.asyncio
@patch("any_llm.providers.together.together.together.AsyncTogether")
async def test_together_aembedding_converts_response(mock_together_class: MagicMock) -> None:
    from together.types import Embedding as TogetherEmbedding

    from any_llm.providers.together.together import TogetherProvider

    mock_client = AsyncMock()
    # Together returns token usage even though its Embedding model does not declare it.
    mock_client.embeddings.create.return_value = TogetherEmbedding.construct(
        object="list",
        model="intfloat/multilingual-e5-large-instruct",
        data=[
            SimpleNamespace(embedding=[0.1, 0.2], index=0, object="embedding"),
            SimpleNamespace(embedding=[0.3, 0.4], index=1, object="embedding"),
        ],
        usage={"prompt_tokens": 9, "total_tokens": 9},
    )
    mock_together_class.return_value = mock_client

    provider = TogetherProvider(api_key="test-api-key")
    result = await provider.aembedding(model="intfloat/multilingual-e5-large-instruct", inputs=["a", "b"])

    mock_client.embeddings.create.assert_called_once_with(
        model="intfloat/multilingual-e5-large-instruct", input=["a", "b"]
    )
    assert result.model == "intfloat/multilingual-e5-large-instruct"
    assert [entry.embedding for entry in result.data] == [[0.1, 0.2], [0.3, 0.4]]
    assert [entry.index for entry in result.data] == [0, 1]
    assert result.usage.prompt_tokens == 9
    assert result.usage.total_tokens == 9


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding_format", ["float", "base64"])
@patch("any_llm.providers.together.together.together.AsyncTogether")
async def test_together_aembedding_handles_encoding_format(
    mock_together_class: MagicMock, encoding_format: str
) -> None:
    from together.types import Embedding as TogetherEmbedding

    from any_llm.providers.together.together import TogetherProvider
    from any_llm.utils.embedding import _encode_vector

    mock_client = AsyncMock()
    mock_client.embeddings.create.return_value = TogetherEmbedding.construct(
        object="list",
        model="intfloat/multilingual-e5-large-instruct",
        data=[SimpleNamespace(embedding=[0.25, -0.5], index=0, object="embedding")],
        usage={"prompt_tokens": 3, "total_tokens": 3},
    )
    mock_together_class.return_value = mock_client

    provider = TogetherProvider(api_key="test-api-key")
    result = await provider.aembedding(
        model="intfloat/multilingual-e5-large-instruct", inputs="a", encoding_format=encoding_format
    )

    mock_client.embeddings.create.assert_called_once_with(model="intfloat/multilingual-e5-large-instruct", input="a")
    expected: list[float] | str = [0.25, -0.5] if encoding_format == "float" else _encode_vector([0.25, -0.5])
    assert result.data[0].embedding == expected


@pytest.mark.asyncio
@patch("any_llm.providers.together.together.together.AsyncTogether")
async def test_together_aembedding_rejects_unknown_encoding_format(mock_together_class: MagicMock) -> None:
    from any_llm.providers.together.together import TogetherProvider

    mock_client = AsyncMock()
    mock_together_class.return_value = mock_client

    provider = TogetherProvider(api_key="test-api-key")
    with pytest.raises(UnsupportedParameterError, match="encoding_format='bogus'"):
        await provider.aembedding(model="m", inputs="a", encoding_format="bogus")

    mock_client.embeddings.create.assert_not_called()


def test_together_embedding_response_without_usage_zero_fills() -> None:
    from together.types import Embedding as TogetherEmbedding

    from any_llm.providers.together.together import TogetherProvider

    response = TogetherEmbedding.construct(
        object="list",
        model="intfloat/multilingual-e5-large-instruct",
        data=[SimpleNamespace(embedding=[0.1], index=0, object="embedding")],
    )

    result = TogetherProvider._convert_embedding_response(response)

    assert result.usage.prompt_tokens == 0
    assert result.usage.total_tokens == 0


def test_together_embedding_response_accepts_model_shaped_usage() -> None:
    """Together sends usage as a pydantic extra today, but a declared field must also work."""
    from together.types import Embedding as TogetherEmbedding

    from any_llm.providers.together.together import TogetherProvider

    response = TogetherEmbedding.construct(
        object="list",
        model="intfloat/multilingual-e5-large-instruct",
        data=[SimpleNamespace(embedding=[0.1], index=0, object="embedding")],
        usage=Usage(prompt_tokens=4, total_tokens=4),
    )

    result = TogetherProvider._convert_embedding_response(response)

    assert result.usage.prompt_tokens == 4
    assert result.usage.total_tokens == 4


def test_together_convert_embedding_params_forwards_kwargs() -> None:
    from any_llm.providers.together.together import TogetherProvider

    assert TogetherProvider._convert_embedding_params("hello", timeout=5) == {"input": "hello", "timeout": 5}


def test_convert_completion_params_sends_prompt_cache_key_in_extra_body() -> None:
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(
        model_id="model",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
        stream_options={"include_usage": True},
        prompt_cache_key="tenant-1",
    )
    result = TogetherProvider._convert_completion_params(params, extra_body={"other": 1})

    assert "prompt_cache_key" not in result
    assert result["extra_body"] == {
        "other": 1,
        "stream_options": {"include_usage": True},
        "prompt_cache_key": "tenant-1",
    }


@pytest.mark.parametrize("parallel_tool_calls", [True, False])
def test_convert_completion_params_sends_parallel_tool_calls_in_extra_body(parallel_tool_calls: bool) -> None:
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(
        model_id="model",
        messages=[{"role": "user", "content": "Hi"}],
        parallel_tool_calls=parallel_tool_calls,
    )
    result = TogetherProvider._convert_completion_params(params)

    assert "parallel_tool_calls" not in result
    assert result["extra_body"] == {"parallel_tool_calls": parallel_tool_calls}


@pytest.mark.asyncio
async def test_acompletion_accepts_prompt_cache_key() -> None:
    from any_llm.providers.together.together import TogetherProvider

    with (
        patch("any_llm.providers.together.together.together.AsyncTogether") as mock_together,
        patch.object(TogetherProvider, "_convert_completion_response", return_value=Mock()),
    ):
        mock_together.return_value.chat.completions.create = AsyncMock(return_value=Mock())
        provider = TogetherProvider(api_key="test-api-key")

        await provider.acompletion(
            model="deepseek-ai/DeepSeek-V4.1-Flash",
            messages=[{"role": "user", "content": "Hi"}],
            prompt_cache_key="tenant-1",
        )

        call_kwargs = mock_together.return_value.chat.completions.create.call_args[1]
        assert "prompt_cache_key" not in call_kwargs
        assert call_kwargs["extra_body"] == {"prompt_cache_key": "tenant-1"}


def _mock_speech_client(mock_together: Mock, audio: bytes = b"RIFF-fake-wav") -> AsyncMock:
    response = Mock()
    response.read = AsyncMock(return_value=audio)
    create = AsyncMock(return_value=response)
    mock_together.return_value.audio.speech.create = create
    return create


@pytest.mark.asyncio
async def test_speech_sends_model_input_voice_and_reads_bytes() -> None:
    from any_llm.providers.together.together import TogetherProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.together.together.together.AsyncTogether") as mock_together:
        create = _mock_speech_client(mock_together, audio=b"audio-bytes")
        provider = TogetherProvider(api_key="test-api-key")

        result = await provider._aspeech(
            AudioSpeechParams(model_id="hexgrad/Kokoro-82M", input="Hello", voice="af_bella")
        )

    assert result == b"audio-bytes"
    create.assert_awaited_once_with(model="hexgrad/Kokoro-82M", input="Hello", voice="af_bella")


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["mp3", "wav"])
async def test_speech_forwards_supported_response_format(response_format: str) -> None:
    from any_llm.providers.together.together import TogetherProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.together.together.together.AsyncTogether") as mock_together:
        create = _mock_speech_client(mock_together)
        provider = TogetherProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(
                model_id="hexgrad/Kokoro-82M",
                input="Hello",
                voice="af_bella",
                response_format=response_format,  # type: ignore[arg-type]
            )
        )

    assert create.call_args.kwargs["response_format"] == response_format


@pytest.mark.asyncio
async def test_speech_forwards_extra_kwargs_to_sdk() -> None:
    from any_llm.providers.together.together import TogetherProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.together.together.together.AsyncTogether") as mock_together:
        create = _mock_speech_client(mock_together)
        provider = TogetherProvider(api_key="test-api-key")

        await provider._aspeech(
            AudioSpeechParams(model_id="cartesia/sonic", input="Bonjour", voice="friendly sidekick"),
            language="fr",
            sample_rate=24000,
        )

    assert create.call_args.kwargs["language"] == "fr"
    assert create.call_args.kwargs["sample_rate"] == 24000


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["opus", "aac", "flac", "pcm"])
async def test_speech_rejects_formats_together_does_not_serve(response_format: str) -> None:
    from any_llm.providers.together.together import TogetherProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.together.together.together.AsyncTogether") as mock_together:
        create = _mock_speech_client(mock_together)
        provider = TogetherProvider(api_key="test-api-key")

        with pytest.raises(UnsupportedParameterError, match="response_format") as excinfo:
            await provider._aspeech(
                AudioSpeechParams(
                    model_id="hexgrad/Kokoro-82M",
                    input="Hello",
                    voice="af_bella",
                    response_format=response_format,  # type: ignore[arg-type]
                )
            )

    assert response_format in str(excinfo.value)
    create.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "value"), [("instructions", "Speak slowly"), ("speed", 1.5)])
async def test_speech_rejects_instructions_and_speed(field: str, value: Any) -> None:
    from any_llm.providers.together.together import TogetherProvider
    from any_llm.types.audio import AudioSpeechParams

    with patch("any_llm.providers.together.together.together.AsyncTogether") as mock_together:
        create = _mock_speech_client(mock_together)
        provider = TogetherProvider(api_key="test-api-key")

        with pytest.raises(UnsupportedParameterError, match=field):
            await provider._aspeech(
                AudioSpeechParams(model_id="hexgrad/Kokoro-82M", input="Hello", voice="af_bella", **{field: value})
            )

    create.assert_not_called()


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        ("https://api.together.ai/v1", "https://api.together.ai/v1/models"),
        ("https://api.together.ai/v1/", "https://api.together.ai/v1/models"),
        ("https://proxy.example/together", "https://proxy.example/together/v1/models"),
    ],
)
@pytest.mark.asyncio
async def test_together_api_base_does_not_repeat_the_api_version(api_base: str, expected_url: str) -> None:
    from any_llm.providers.together.together import TogetherProvider

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[])

    provider = TogetherProvider(
        api_key="test-api-key",
        api_base=api_base,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    await provider.alist_models()

    assert requests[0].url == expected_url


def _together_sse_chunk(finish_reason: str | None, *, choices: bool = True) -> str:
    choice = {"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": finish_reason}
    chunk = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "model",
        "choices": [choice] if choices else [],
    }
    return f"data: {json.dumps(chunk)}\n\n"


async def _together_completion_stream(*events: str) -> AsyncIterator[ChatCompletionChunk]:
    from any_llm.providers.together.together import TogetherProvider

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join(events))

    provider = TogetherProvider(
        api_key="test-api-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    result = await provider.acompletion(model="model", messages=[{"role": "user", "content": "Hi"}], stream=True)
    async for chunk in result:
        yield chunk


@pytest.mark.asyncio
async def test_stream_raises_when_it_ends_before_finish_reason() -> None:
    stream = _together_completion_stream(_together_sse_chunk(None), _together_sse_chunk(None))

    assert [(await anext(stream)).choices[0].delta.content for _ in range(2)] == ["Hi", "Hi"]
    with pytest.raises(ProviderError, match=r"finish_reason for choice\(s\) \[0\]"):
        await anext(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        [_together_sse_chunk(None), _together_sse_chunk("stop")],
        [_together_sse_chunk("stop"), _together_sse_chunk(None)],
        [_together_sse_chunk("stop"), _together_sse_chunk(None, choices=False)],
        [],
    ],
    ids=["finished", "choice-repeated-after-finish", "trailing-usage-only", "empty"],
)
async def test_stream_ends_normally(events: list[str]) -> None:
    assert len([chunk async for chunk in _together_completion_stream(*events)]) == len(events)


@pytest.mark.parametrize(
    ("max_tokens", "max_completion_tokens", "expected"),
    [(None, 77, 77), (33, 77, 77), (33, None, 33)],
)
def test_convert_completion_params_sends_the_output_token_limit_as_max_tokens(
    max_tokens: int | None, max_completion_tokens: int | None, expected: int
) -> None:
    """`chat.completions.create` has no `max_completion_tokens` argument, so the OpenAI name is sent as `max_tokens`."""
    from any_llm.providers.together.together import TogetherProvider

    params = CompletionParams(
        model_id="model",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=max_tokens,
        max_completion_tokens=max_completion_tokens,
    )
    result = TogetherProvider._convert_completion_params(params)

    assert result["max_tokens"] == expected
    assert "max_completion_tokens" not in result
