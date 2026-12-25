import dataclasses
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from azure.ai.inference.models import ChatCompletions, JsonSchemaFormat, ModelInfo, StreamingChatCompletionsUpdate
from azure.core.exceptions import HttpResponseError

from any_llm.exceptions import MissingApiKeyError, ProviderError
from any_llm.providers.azure.azure import _BLOCKED_REDIRECT_HEADERS, AzureProvider
from any_llm.providers.azure.utils import (
    _convert_model_info_to_list,
    _convert_response,
    _convert_response_format,
    _create_openai_chunk_from_azure_chunk,
    _ToolCallIndexer,
)
from any_llm.types.completion import ChatCompletionMessageFunctionToolCall, CompletionParams
from any_llm.types.messages import MessageDeltaEvent, MessageStopEvent
from any_llm.types.model import Model
from any_llm.utils.streaming import accumulate_chunks


@contextmanager
def mock_azure_provider():  # type: ignore[no-untyped-def]
    with (
        patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client,
        patch("any_llm.providers.azure.azure._convert_response") as mock_convert_response,
    ):
        mock_client_instance = MagicMock()
        mock_chat_client.return_value = mock_client_instance

        mock_response = MagicMock()
        mock_client_instance.complete = AsyncMock(return_value=mock_response)

        yield mock_client_instance, mock_convert_response, mock_chat_client


@contextmanager
def mock_azure_streaming_provider():  # type: ignore[no-untyped-def]
    with (
        patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client,
        patch("any_llm.providers.azure.azure._stream_completion_async") as mock_stream_completion,
    ):
        mock_client_instance = MagicMock()
        mock_chat_client.return_value = mock_client_instance

        mock_openai_chunk1 = MagicMock()
        mock_openai_chunk2 = MagicMock()
        mock_stream_completion.return_value = [mock_openai_chunk1, mock_openai_chunk2]

        yield mock_client_instance, mock_stream_completion, mock_chat_client


@pytest.mark.asyncio
async def test_azure_with_api_key_and_api_base() -> None:
    api_key = "test-api-key"
    custom_endpoint = "https://test.eu.models.ai.azure.com"

    messages = [{"role": "user", "content": "Hello"}]
    with mock_azure_provider() as (mock_client, mock_convert_response, mock_chat_client):
        provider = AzureProvider(api_key=api_key, api_base=custom_endpoint)
        await provider._acompletion(CompletionParams(model_id="model-id", messages=messages))

        mock_chat_client.assert_called_once()

        mock_client.complete.assert_called_once_with(
            model="model-id",
            messages=messages,
        )

        mock_convert_response.assert_called_once_with(mock_client.complete.return_value)


@pytest.mark.asyncio
async def test_azure_with_api_version() -> None:
    api_key = "test-api-key"
    custom_endpoint = "https://test.eu.models.ai.azure.com"

    messages = [{"role": "user", "content": "Hello"}]
    with mock_azure_provider() as (_, _, mock_chat_client):
        with patch("any_llm.providers.azure.azure.AzureKeyCredential") as mock_azure_key_credential:
            provider = AzureProvider(api_key=api_key, api_base=custom_endpoint, api_version="2025-04-01-preview")
            await provider._acompletion(
                CompletionParams(model_id="model-id", messages=messages),
            )

            mock_chat_client.assert_called_once_with(
                endpoint=custom_endpoint,
                credential=mock_azure_key_credential(api_key),
                api_version="2025-04-01-preview",
                blocked_redirect_headers=_BLOCKED_REDIRECT_HEADERS,
            )


@pytest.mark.asyncio
async def test_azure_with_tools() -> None:
    api_key = "test-api-key"
    custom_endpoint = "https://aoairesource.openai.azure.com"

    messages = [{"role": "user", "content": "Hello"}]
    tools = {"type": "function", "function": "foo"}
    tool_choice = "auto"
    with mock_azure_provider() as (mock_client, mock_convert_response, _):
        provider = AzureProvider(api_key=api_key, api_base=custom_endpoint)
        await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=messages,
                tools=[tools] if isinstance(tools, dict) else tools,
                tool_choice=tool_choice,
            )
        )

        mock_client.complete.assert_called_once_with(
            model="model-id",
            messages=messages,
            tools=[tools],
            tool_choice=tool_choice,
        )

        mock_convert_response.assert_called_once_with(mock_client.complete.return_value)


@pytest.mark.asyncio
async def test_azure_streaming() -> None:
    api_key = "test-api-key"
    custom_endpoint = "https://test.eu.models.ai.azure.com"

    messages = [{"role": "user", "content": "Hello"}]

    provider = AzureProvider(api_key=api_key, api_base=custom_endpoint)

    with patch.object(provider, "_stream_completion_async") as mock_stream_completion:
        mock_openai_chunk1 = MagicMock()
        mock_openai_chunk2 = MagicMock()
        mock_stream_completion.return_value = [mock_openai_chunk1, mock_openai_chunk2]

        result = await provider._acompletion(CompletionParams(model_id="model-id", messages=messages, stream=True))

        assert mock_stream_completion.call_count == 1

        call_args = mock_stream_completion.call_args
        assert call_args is not None
        args, kwargs = call_args
        assert len(args) == 2  # model, messages
        assert args[0] == "model-id"  # model
        assert args[1] == messages  # messages
        assert kwargs.get("stream") is True

        assert isinstance(result, list)
        assert len(result) == 2


def test_convert_response_format_from_dict() -> None:
    response_format_dict = {
        "json_schema": {
            "name": "TestSchema",
            "schema": {"type": "object", "properties": {"field": {"type": "string"}}},
            "description": "A test schema",
            "strict": True,
        }
    }

    result = _convert_response_format(response_format_dict)

    assert isinstance(result, JsonSchemaFormat)
    assert result.name == "TestSchema"
    assert result.schema == {"type": "object", "properties": {"field": {"type": "string"}}}
    assert result.description == "A test schema"
    assert result.strict is True


def test_convert_response_format_from_dataclass() -> None:
    @dataclasses.dataclass
    class CityResponse:
        city_name: str

    result = _convert_response_format(CityResponse)

    assert isinstance(result, JsonSchemaFormat)
    assert result.name == "CityResponse"
    assert "city_name" in result.schema["properties"]
    assert result.schema["additionalProperties"] is False
    assert result.strict is True


def test_convert_response_format_from_dict_invalid() -> None:
    invalid_dict = {"type": "json_object"}

    with pytest.raises(ValueError, match="Response format must be a structured type or a dict with a json_schema key"):
        _convert_response_format(invalid_dict)


@pytest.mark.asyncio
async def test_azure_with_token_credential() -> None:
    """Test that AzureProvider accepts a TokenCredential for Entra ID auth."""
    custom_endpoint = "https://test.eu.models.ai.azure.com"
    mock_credential = MagicMock()

    messages = [{"role": "user", "content": "Hello"}]
    with mock_azure_provider() as (mock_client, mock_convert_response, mock_chat_client):
        provider = AzureProvider(api_base=custom_endpoint, credential=mock_credential)
        await provider._acompletion(CompletionParams(model_id="model-id", messages=messages))

        mock_chat_client.assert_called_once_with(
            endpoint=custom_endpoint,
            credential=mock_credential,
            blocked_redirect_headers=_BLOCKED_REDIRECT_HEADERS,
        )

        mock_client.complete.assert_called_once_with(
            model="model-id",
            messages=messages,
        )

        mock_convert_response.assert_called_once_with(mock_client.complete.return_value)


@pytest.mark.asyncio
async def test_azure_token_credential_ignores_api_key() -> None:
    """Test that when a credential is provided, api_key is ignored."""
    custom_endpoint = "https://test.eu.models.ai.azure.com"
    mock_credential = MagicMock()

    with mock_azure_provider() as (_, _, mock_chat_client):
        AzureProvider(api_key="should-be-ignored", api_base=custom_endpoint, credential=mock_credential)

        mock_chat_client.assert_called_once_with(
            endpoint=custom_endpoint,
            credential=mock_credential,
            blocked_redirect_headers=_BLOCKED_REDIRECT_HEADERS,
        )


def test_azure_no_api_key_no_credential_raises() -> None:
    """Test that omitting both api_key and credential raises MissingApiKeyError."""
    custom_endpoint = "https://test.eu.models.ai.azure.com"

    with mock_azure_provider():
        with pytest.raises(MissingApiKeyError):
            AzureProvider(api_base=custom_endpoint)


def test_convert_completion_params_drops_stream_options() -> None:
    """stream_options is an OpenAI-only knob (set by the Messages bridge for
    streaming usage); the Azure AI Inference SDK does not model it and forwards
    unknown kwargs to the transport, which rejects them, so it must be dropped."""
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    result = AzureProvider._convert_completion_params(params)
    assert "stream_options" not in result


@pytest.mark.parametrize(
    ("max_tokens", "max_completion_tokens", "expected"),
    [
        (None, 77, {"model_extras": {"max_completion_tokens": 77, "max_tokens": None}}),
        (33, 77, {"model_extras": {"max_completion_tokens": 77, "max_tokens": None}}),
        (33, 0, {"model_extras": {"max_completion_tokens": 0, "max_tokens": None}}),
        (33, None, {"max_tokens": 33}),
        (None, None, {}),
    ],
)
def test_max_completion_tokens_is_sent_in_model_extras(
    max_tokens: int | None, max_completion_tokens: int | None, expected: dict[str, Any]
) -> None:
    """`complete` has no `max_completion_tokens` argument, so it goes into the request body through `model_extras`."""
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=max_tokens,
        max_completion_tokens=max_completion_tokens,
    )

    assert AzureProvider._convert_completion_params(params) == expected


def test_max_completion_tokens_keeps_caller_model_extras() -> None:
    params = CompletionParams(
        model_id="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=77,
    )
    result = AzureProvider._convert_completion_params(
        params, model_extras={"safe_prompt": True, "max_completion_tokens": 5}
    )

    assert result["model_extras"] == {"max_completion_tokens": 77, "max_tokens": None, "safe_prompt": True}


@pytest.mark.asyncio
async def test_max_completion_tokens_replaces_client_max_tokens_in_request_body() -> None:
    """The SDK adds a `max_tokens` default set on the client to every request."""
    provider = AzureProvider(api_key="test-api-key", api_base="https://test.models.ai.azure.com", max_tokens=33)
    run = AsyncMock(side_effect=HttpResponseError("stop"))

    with patch.object(provider.chat_client._client._pipeline, "run", run), pytest.raises(HttpResponseError):
        await provider._acompletion(
            CompletionParams(
                model_id="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=77,
            )
        )

    body = json.loads(run.call_args.args[0].content)
    assert body["max_completion_tokens"] == 77
    assert "max_tokens" not in body


def test_supports_list_models_flag() -> None:
    """Azure exposes list_models via get_model_info(), so the capability flag is True."""
    assert AzureProvider.SUPPORTS_LIST_MODELS is True


def test_convert_model_info_to_list() -> None:
    """Azure's /info route describes the single model behind the endpoint, so the OpenAI-shaped
    list_models() result is always exactly one item, built from that model's name and provider."""
    model_info = ModelInfo(
        model_name="Phi-4",
        model_type="chat_completion",
        model_provider_name="Microsoft Research",
    )

    result = _convert_model_info_to_list(model_info)

    assert result == [
        Model(id="Phi-4", object="model", created=0, owned_by="Microsoft Research"),
    ]


@pytest.mark.asyncio
async def test_alist_models_calls_get_model_info_on_the_chat_client() -> None:
    """_alist_models must go through get_model_info(), the only model-info route the Azure AI
    Inference SDK exposes (there is no catalog-listing endpoint)."""
    custom_endpoint = "https://test.eu.models.ai.azure.com"

    with mock_azure_provider() as (mock_client_instance, _, _):
        model_info = ModelInfo(
            model_name="Phi-4",
            model_type="chat_completion",
            model_provider_name="Microsoft Research",
        )
        mock_client_instance.get_model_info = AsyncMock(return_value=model_info)

        provider = AzureProvider(api_key="test-key", api_base=custom_endpoint)
        result = await provider._alist_models()

        mock_client_instance.get_model_info.assert_called_once()
        assert result == [
            Model(id="Phi-4", object="model", created=0, owned_by="Microsoft Research"),
        ]


@pytest.mark.asyncio
async def test_alist_models_propagates_http_response_error_for_unsupported_endpoints() -> None:
    """get_model_info() raises HttpResponseError for GitHub Models and Azure OpenAI endpoints
    (it only works for Serverless API / Managed Compute). _alist_models must let that error
    propagate unchanged rather than swallowing it into an empty list."""
    custom_endpoint = "https://test.openai.azure.com"

    with mock_azure_provider() as (mock_client_instance, _, _):
        mock_client_instance.get_model_info = AsyncMock(
            side_effect=HttpResponseError(message="This method is not supported for the provided endpoint.")
        )

        provider = AzureProvider(api_key="test-key", api_base=custom_endpoint)

        with pytest.raises(HttpResponseError):
            await provider._alist_models()


def _azure_stream_chunk(delta: dict[str, Any], finish_reason: str | None = None) -> StreamingChatCompletionsUpdate:
    return StreamingChatCompletionsUpdate(
        {
            "id": "chatcmpl-1",
            "created": 1,
            "model": "gpt-4.1-nano",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason, "content_filter_results": {}}],
        }
    )


def test_streamed_finish_reason_on_an_empty_delta_is_kept() -> None:
    """Azure ends a stream with a chunk whose delta is empty and which carries the finish_reason."""
    azure_chunk = _azure_stream_chunk({}, "stop")

    chunk = _create_openai_chunk_from_azure_chunk(azure_chunk)

    assert len(chunk.choices) == 1
    assert chunk.choices[0].finish_reason == "stop"
    assert chunk.choices[0].delta.content is None


# Azure OpenAI's tool call stream: arguments arrive over several chunks, and only the last chunk,
# whose delta is empty, carries the finish_reason.
AZURE_TOOL_CALL_STREAM: list[dict[str, Any]] = [
    {
        "role": "assistant",
        "tool_calls": [
            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
        ],
    },
    {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": "Paris"}'}}]},
]


def _mock_azure_stream(mock_client: MagicMock) -> None:
    async def stream() -> AsyncIterator[StreamingChatCompletionsUpdate]:
        for delta in AZURE_TOOL_CALL_STREAM:
            yield _azure_stream_chunk(delta)
        yield _azure_stream_chunk({}, "tool_calls")

    mock_client.complete = AsyncMock(side_effect=lambda **_: stream())


@pytest.mark.asyncio
async def test_streamed_tool_call_accumulates_with_its_finish_reason() -> None:
    with patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client:
        _mock_azure_stream(mock_chat_client.return_value)
        provider = AzureProvider(api_key="test-key", api_base="https://test.example.com")

        stream = await provider.acompletion(
            model="gpt-4.1-nano", messages=[{"role": "user", "content": "Weather in Paris?"}], stream=True
        )
        assert isinstance(stream, AsyncIterator)
        completion = accumulate_chunks([chunk async for chunk in stream])

    assert completion.choices[0].finish_reason == "tool_calls"
    tool_calls = completion.choices[0].message.tool_calls
    assert tool_calls is not None
    assert isinstance(tool_calls[0], ChatCompletionMessageFunctionToolCall)
    assert tool_calls[0].function.arguments == '{"city": "Paris"}'


@pytest.mark.asyncio
async def test_streamed_tool_call_completes_a_messages_stream_as_tool_use() -> None:
    with patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client:
        _mock_azure_stream(mock_chat_client.return_value)
        provider = AzureProvider(api_key="test-key", api_base="https://test.example.com")

        stream = await provider.amessages(
            model="gpt-4.1-nano",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            max_tokens=64,
            stream=True,
        )
        assert isinstance(stream, AsyncIterator)
        events = [event async for event in stream]

    assert isinstance(events[-1], MessageStopEvent)
    assert isinstance(events[-2], MessageDeltaEvent)
    assert events[-2].delta.stop_reason == "tool_use"


def _mock_azure_deltas(mock_client: MagicMock, deltas: list[dict[str, Any]]) -> None:
    async def stream() -> AsyncIterator[StreamingChatCompletionsUpdate]:
        for delta in deltas:
            yield _azure_stream_chunk(delta)
        yield _azure_stream_chunk({}, "tool_calls")

    mock_client.complete = AsyncMock(side_effect=lambda **_: stream())


async def _stream_tool_calls(deltas: list[dict[str, Any]]) -> tuple[list[int], list[tuple[str, str]]]:
    with patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client:
        _mock_azure_deltas(mock_chat_client.return_value, deltas)
        provider = AzureProvider(api_key="test-key", api_base="https://test.example.com")

        stream = await provider.acompletion(
            model="gpt-4.1-nano", messages=[{"role": "user", "content": "Weather and time?"}], stream=True
        )
        assert isinstance(stream, AsyncIterator)
        chunks = [chunk async for chunk in stream]

    indexes = [tc.index for chunk in chunks for tc in (chunk.choices[0].delta.tool_calls or [])]
    tool_calls = accumulate_chunks(chunks).choices[0].message.tool_calls
    assert tool_calls is not None
    calls = []
    for tc in tool_calls:
        assert isinstance(tc, ChatCompletionMessageFunctionToolCall)
        calls.append((tc.function.name, tc.function.arguments))
    return indexes, calls


@pytest.mark.asyncio
async def test_parallel_tool_calls_without_a_wire_index_get_distinct_indexes() -> None:
    deltas: list[dict[str, Any]] = [
        {"tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]},
        {"tool_calls": [{"function": {"arguments": '{"city": "Paris"}'}}]},
        {"tool_calls": [{"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": ""}}]},
        {"tool_calls": [{"function": {"arguments": '{"tz": "CET"}'}}]},
    ]

    indexes, calls = await _stream_tool_calls(deltas)

    assert indexes == [0, 0, 1, 1]
    assert calls == [("get_weather", '{"city": "Paris"}'), ("get_time", '{"tz": "CET"}')]


@pytest.mark.asyncio
async def test_streamed_tool_call_keeps_the_wire_index() -> None:
    """Both calls open in one chunk, then the first one continues: only the wire index says which."""
    deltas: list[dict[str, Any]] = [
        {
            "tool_calls": [
                {"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": ""}},
                {"index": 1, "id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": ""}},
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": "Paris"}'}}]},
        {"tool_calls": [{"index": 1, "function": {"arguments": '{"tz": "CET"}'}}]},
    ]

    indexes, calls = await _stream_tool_calls(deltas)

    assert indexes == [0, 1, 0, 1]
    assert calls == [("get_weather", '{"city": "Paris"}'), ("get_time", '{"tz": "CET"}')]


def test_tool_call_indexer_continues_a_repeated_id_and_tracks_each_choice() -> None:
    indexer = _ToolCallIndexer()

    assert indexer.index_for(0, None) == 0
    assert indexer.index_for(0, "call_a") == 0
    assert indexer.index_for(0, "call_a") == 0
    assert indexer.index_for(0, "call_b") == 1
    assert indexer.index_for(0, None) == 1
    assert indexer.index_for(1, "call_c") == 0
    assert indexer.index_for(1, None) == 0


def test_azure_clients_drop_the_api_key_header_when_a_redirect_changes_domain() -> None:
    with (
        patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client,
        patch("any_llm.providers.azure.azure.aio.EmbeddingsClient") as mock_embeddings_client,
    ):
        AzureProvider(api_key="test-api-key", api_base="https://test.eu.models.ai.azure.com")

    for mock_client in (mock_chat_client, mock_embeddings_client):
        blocked = mock_client.call_args.kwargs["blocked_redirect_headers"]
        assert "api-key" in blocked
        assert "Authorization" in blocked


def test_azure_keeps_caller_blocked_redirect_headers() -> None:
    with (
        patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client,
        patch("any_llm.providers.azure.azure.aio.EmbeddingsClient"),
    ):
        AzureProvider(
            api_key="test-api-key",
            api_base="https://test.eu.models.ai.azure.com",
            blocked_redirect_headers=["api-key"],
        )

    assert mock_chat_client.call_args.kwargs["blocked_redirect_headers"] == ["api-key"]


def _azure_usage_only_chunk() -> StreamingChatCompletionsUpdate:
    return StreamingChatCompletionsUpdate(
        {
            "id": "chatcmpl-1",
            "created": 1,
            "model": "gpt-4.1-nano",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


async def _azure_completion_stream(chunks: list[StreamingChatCompletionsUpdate]) -> AsyncGenerator[Any]:
    async def stream() -> AsyncIterator[StreamingChatCompletionsUpdate]:
        for chunk in chunks:
            yield chunk

    with patch("any_llm.providers.azure.azure.aio.ChatCompletionsClient") as mock_chat_client:
        mock_chat_client.return_value.complete = AsyncMock(side_effect=lambda **_: stream())
        provider = AzureProvider(api_key="test-key", api_base="https://test.example.com")
        result = await provider.acompletion(
            model="gpt-4.1-nano", messages=[{"role": "user", "content": "Hello"}], stream=True
        )
        assert isinstance(result, AsyncIterator)
        async for chunk in result:
            yield chunk


@pytest.mark.asyncio
async def test_stream_raises_when_it_ends_before_finish_reason() -> None:
    stream = _azure_completion_stream([_azure_stream_chunk({"content": "Hi"}), _azure_stream_chunk({"content": "Hi"})])

    assert [(await anext(stream)).choices[0].delta.content for _ in range(2)] == ["Hi", "Hi"]
    with pytest.raises(ProviderError, match=r"finish_reason for choice\(s\) \[0\]"):
        await anext(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        [_azure_stream_chunk({"content": "Hi"}), _azure_stream_chunk({}, "stop")],
        [_azure_stream_chunk({}, "stop"), _azure_stream_chunk({})],
        [_azure_stream_chunk({}, "stop"), _azure_usage_only_chunk()],
        [],
    ],
    ids=["finished", "choice-repeated-after-finish", "trailing-usage-only", "empty"],
)
async def test_stream_ends_normally(chunks: list[StreamingChatCompletionsUpdate]) -> None:
    assert len([chunk async for chunk in _azure_completion_stream(chunks)]) == len(chunks)


_USAGE_WITH_DETAILS = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15,
    "prompt_tokens_details": {"cached_tokens": 4},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


def test_convert_response_keeps_cached_and_reasoning_tokens() -> None:
    response = ChatCompletions(
        {
            "id": "chatcmpl-1",
            "created": 1,
            "model": "gpt-4.1-nano",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": _USAGE_WITH_DETAILS,
        }
    )

    usage = _convert_response(response).usage

    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2


def test_stream_chunk_keeps_cached_and_reasoning_tokens() -> None:
    chunk = StreamingChatCompletionsUpdate(
        {
            "id": "chatcmpl-1",
            "created": 1,
            "model": "gpt-4.1-nano",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": _USAGE_WITH_DETAILS,
        }
    )

    usage = _create_openai_chunk_from_azure_chunk(chunk).usage

    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2
