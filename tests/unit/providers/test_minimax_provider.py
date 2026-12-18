import json
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from openai._models import construct_type
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk as OpenAIChatCompletionChunk,
)
from openai.types.chat.chat_completion_chunk import (
    Choice as OpenAIChunkChoice,
)
from openai.types.chat.chat_completion_chunk import (
    ChoiceDelta as OpenAIChoiceDelta,
)
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel

from any_llm import AnyLLM
from any_llm.exceptions import UnsupportedParameterError
from any_llm.providers.minimax.minimax import MinimaxProvider
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, ReasoningEffort

if TYPE_CHECKING:
    from openai._streaming import AsyncStream


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "sk-minimax-test-123")


async def _iter_chunks(chunks: list[OpenAIChatCompletionChunk]) -> AsyncIterator[OpenAIChatCompletionChunk]:
    for chunk in chunks:
        yield chunk


def test_provider_basics() -> None:
    """Test provider instantiation and basic attributes."""
    p = MinimaxProvider(api_key="sk-test")
    assert p.PROVIDER_NAME == "minimax"
    assert p.API_BASE == "https://api.minimax.io/v1"
    assert p.SUPPORTS_COMPLETION is True
    assert p.SUPPORTS_COMPLETION_STREAMING is True
    assert p.SUPPORTS_COMPLETION_REASONING is True
    assert p.SUPPORTS_EMBEDDING is False
    assert p.SUPPORTS_COMPLETION_IMAGE is True
    assert p.SUPPORTS_COMPLETION_PDF is False
    assert p.SUPPORTS_LIST_MODELS is False


def test_factory_integration() -> None:
    """Test that the provider factory can create and discover the provider."""
    p = AnyLLM.create("minimax", api_key="sk-1")
    assert isinstance(p, MinimaxProvider)
    assert p.PROVIDER_NAME == "minimax"

    supported = AnyLLM.get_supported_providers()
    assert "minimax" in supported


def test_unsupported_response_format() -> None:
    """Test that response_format raises UnsupportedParameterError."""

    class ResponseModel(BaseModel):
        answer: str

    params = CompletionParams(
        model_id="MiniMax-M2",
        messages=[{"role": "user", "content": "Hello"}],
        response_format=ResponseModel,
    )
    with pytest.raises(UnsupportedParameterError, match="'response_format' is not supported for minimax"):
        MinimaxProvider._convert_completion_params(params)


def test_convert_completion_params_without_response_format() -> None:
    """Test that params are converted correctly when no response_format is set."""
    params = CompletionParams(
        model_id="MiniMax-M2",
        messages=[{"role": "user", "content": "Hello"}],
        temperature=0.7,
    )
    result = MinimaxProvider._convert_completion_params(params)
    assert result["temperature"] == 0.7
    assert "model_id" not in result
    assert "messages" not in result


def test_provider_metadata() -> None:
    """Test provider metadata is correctly configured."""
    metadata = MinimaxProvider.get_provider_metadata()
    assert metadata.name == "minimax"
    assert metadata.env_key == "MINIMAX_API_KEY"
    assert metadata.doc_url == "https://www.minimax.io/platform_overview"
    assert metadata.completion is True
    assert metadata.embedding is False
    assert metadata.image is True


@pytest.mark.asyncio
async def test_stream_preserves_usage_only_chunk() -> None:
    """Keep usage-only tail chunks while filtering unrelated empty chunks."""
    provider = MinimaxProvider(api_key="sk-test")
    chunks = [
        OpenAIChatCompletionChunk(
            id="minimax-content",
            choices=[
                OpenAIChunkChoice(
                    index=0,
                    finish_reason=None,
                    delta=OpenAIChoiceDelta(content="answer"),
                )
            ],
            created=1234567890,
            model="MiniMax-M3",
            object="chat.completion.chunk",
        ),
        OpenAIChatCompletionChunk(
            id="minimax-empty",
            choices=[],
            created=1234567890,
            model="MiniMax-M3",
            object="chat.completion.chunk",
        ),
        OpenAIChatCompletionChunk(
            id="minimax-usage",
            choices=[],
            created=1234567890,
            model="MiniMax-M3",
            object="chat.completion.chunk",
            usage=CompletionUsage(prompt_tokens=11, completion_tokens=2, total_tokens=13),
        ),
    ]
    stream = cast("AsyncStream[OpenAIChatCompletionChunk]", _iter_chunks(chunks))

    converted = provider._convert_completion_response_async(stream)

    assert not isinstance(converted, ChatCompletion)
    result: list[ChatCompletionChunk] = [chunk async for chunk in converted]
    assert len(result) == 2
    assert result[0].choices[0].delta.content == "answer"
    assert result[0].usage is None
    assert result[1].choices == []
    assert result[1].usage is not None
    assert result[1].usage.prompt_tokens == 11
    assert result[1].usage.completion_tokens == 2
    assert result[1].usage.total_tokens == 13


@pytest.mark.asyncio
async def test_stream_preserves_usage_on_chunk_without_delta() -> None:
    """Minimax attaches usage to a terminal chunk whose choice has no delta (see #657)."""
    provider = MinimaxProvider(api_key="sk-test")
    terminal = cast(
        "OpenAIChatCompletionChunk",
        construct_type(
            value={
                "id": "minimax-terminal",
                "object": "chat.completion.chunk",
                "created": 1234567890,
                "model": "MiniMax-M3",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "answer"}}
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            },
            type_=OpenAIChatCompletionChunk,
        ),
    )
    assert terminal.choices[0].delta is None

    stream = cast("AsyncStream[OpenAIChatCompletionChunk]", _iter_chunks([terminal]))
    converted = provider._convert_completion_response_async(stream)

    assert not isinstance(converted, ChatCompletion)
    result: list[ChatCompletionChunk] = [chunk async for chunk in converted]
    assert len(result) == 1
    assert result[0].choices == []
    assert result[0].usage is not None
    assert result[0].usage.total_tokens == 13


def _mock_chat_provider(api_base: str | None, message: dict[str, str]) -> tuple[MinimaxProvider, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": json.loads(request.content)["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            },
        )

    provider = MinimaxProvider(
        api_key="test-key",
        api_base=api_base,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle_request)),
        max_retries=0,
    )
    return provider, requests


@pytest.mark.asyncio
@pytest.mark.parametrize("api_base", [None, "https://api.minimaxi.com/v1", "https://custom.example/v1"])
async def test_request_targets_api_base(api_base: str | None) -> None:
    provider, requests = _mock_chat_provider(api_base, {"role": "assistant", "content": "ok"})
    try:
        await provider.acompletion(model="MiniMax-M3.1-Flash", messages=[{"role": "user", "content": "Hello"}])
    finally:
        await provider.client.close()

    assert len(requests) == 1
    assert str(requests[0].url) == f"{api_base or MinimaxProvider.API_BASE}/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == "MiniMax-M3.1-Flash"
    assert body["messages"] == [{"role": "user", "content": "Hello"}]
    assert "reasoning_effort" not in body


@pytest.mark.asyncio
async def test_completion_preserves_image_input() -> None:
    provider, requests = _mock_chat_provider(None, {"role": "assistant", "content": "A square"})
    content = [
        {"type": "text", "text": "What shape is shown?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/shape.png"}},
    ]
    try:
        await provider.acompletion(model="MiniMax-M4", messages=[{"role": "user", "content": content}])
    finally:
        await provider.client.close()

    assert json.loads(requests[0].content)["messages"] == [{"role": "user", "content": content}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effort", "expected"),
    [("auto", None), ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"), ("max", "max")],
)
async def test_reasoning_effort_reaches_request(effort: ReasoningEffort, expected: str | None) -> None:
    provider, requests = _mock_chat_provider(None, {"role": "assistant", "content": "ok"})
    try:
        await provider.acompletion(
            model="MiniMax-M3.1-Flash",
            messages=[{"role": "user", "content": "Hello"}],
            reasoning_effort=effort,
        )
    finally:
        await provider.client.close()

    body = json.loads(requests[0].content)
    if expected is None:
        assert "reasoning_effort" not in body
    else:
        assert body["reasoning_effort"] == expected


@pytest.mark.asyncio
async def test_reasoning_content_field_is_extracted() -> None:
    """MiniMax-M3.1-Flash always returns thinking in `reasoning_content` rather than `<think>` tags."""
    provider, _ = _mock_chat_provider(
        None, {"role": "assistant", "content": "9.9", "reasoning_content": "Compare the decimals."}
    )
    try:
        result = await provider.acompletion(
            model="MiniMax-M3.1-Flash", messages=[{"role": "user", "content": "Which is bigger, 9.11 or 9.9?"}]
        )
    finally:
        await provider.client.close()

    assert isinstance(result, ChatCompletion)
    assert result.choices[0].message.content == "9.9"
    assert result.choices[0].message.reasoning is not None
    assert result.choices[0].message.reasoning.content == "Compare the decimals."
