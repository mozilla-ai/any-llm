import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat.chat_completion import ChatCompletion as OpenAIChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk as OpenAIChatCompletionChunk

from any_llm import AnyLLM
from any_llm.providers.nebius import NebiusProvider
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk


def test_nebius_supports_responses() -> None:
    provider = AnyLLM.create("nebius", api_key="dummy_key")
    assert provider.SUPPORTS_RESPONSES is True


def test_nebius_defaults_to_token_factory_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEBIUS_API_BASE", raising=False)
    provider = NebiusProvider(api_key="dummy_key")
    assert str(provider.client.base_url).rstrip("/") == "https://api.tokenfactory.nebius.com/v1"


def test_nebius_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_BASE", "https://proxy.internal/v1")
    provider = NebiusProvider(api_key="dummy_key")
    assert str(provider.client.base_url).rstrip("/") == "https://proxy.internal/v1"


class _FakeStream:
    def __init__(self, chunks: list[OpenAIChatCompletionChunk]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[OpenAIChatCompletionChunk]:
        for chunk in self._chunks:
            yield chunk

    async def close(self) -> None:
        self.closed = True


def _chunk(call: dict[str, Any] | None, choice: int = 0, finish: str | None = None) -> OpenAIChatCompletionChunk:
    return OpenAIChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-nebius",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "openai/gpt-oss-120b",
            "choices": [{"index": choice, "delta": {"tool_calls": [call] if call else None}, "finish_reason": finish}],
        }
    )


def _opening(index: int) -> dict[str, Any]:
    return {"index": index, "id": f"call_{index}", "type": "function", "function": {"name": "get_weather"}}


def _arguments(index: int, text: str) -> dict[str, Any]:
    return {"index": index, "function": {"arguments": text}}


async def _stream(source: _FakeStream) -> AsyncIterator[ChatCompletionChunk]:
    provider = NebiusProvider(api_key="dummy_key")
    with patch.object(provider.client.chat.completions, "create", new=AsyncMock(return_value=source)):
        result = await provider.acompletion(
            model="openai/gpt-oss-120b", messages=[{"role": "user", "content": "Hi"}], stream=True
        )
    assert not isinstance(result, ChatCompletion)
    return result


@pytest.mark.asyncio
async def test_nebius_stream_reassembles_misnumbered_arguments() -> None:
    deltas = [_opening(0), _arguments(0, '{"location": "Paris,'), _arguments(1, ' France"}')]
    source = _FakeStream([*(_chunk(delta) for delta in deltas), _chunk(None, finish="tool_calls")])
    arguments: dict[int, str] = {}
    async for chunk in await _stream(source):
        for choice in chunk.choices:
            for call in choice.delta.tool_calls or []:
                if call.function:
                    arguments[call.index] = arguments.get(call.index, "") + (call.function.arguments or "")

    assert set(arguments) == {0}
    assert json.loads(arguments[0]) == {"location": "Paris, France"}
    assert source.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        pytest.param(
            [_opening(0), _arguments(1, "{}"), _opening(1), _arguments(1, "{"), _arguments(2, "}")],
            [0, 0, 1, 1, 1],
            id="real-second-call",
        ),
        pytest.param(
            [_opening(0), _opening(1), _arguments(0, "{}"), _arguments(1, "{}")],
            [0, 1, 0, 1],
            id="interleaved-calls",
        ),
        pytest.param([_arguments(1, "{}")], [1], id="no-call-opened"),
        pytest.param([_opening(0), _arguments(9, "{}")], [0, 9], id="non-adjacent-index"),
        pytest.param([_opening(0), {"index": 1}, _arguments(1, "")], [0, 1, 1], id="no-argument-fragment"),
        pytest.param([_opening(1), _opening(0), _arguments(1, "{}")], [1, 0, 1], id="already-open-next-index"),
    ],
)
async def test_nebius_stream_repairs_tool_call_indexes(deltas: list[dict[str, Any]], expected: list[int]) -> None:
    source = _FakeStream([*(_chunk(delta) for delta in deltas), _chunk(None, finish="tool_calls")])

    indexes = [
        call.index
        async for chunk in await _stream(source)
        for choice in chunk.choices
        for call in choice.delta.tool_calls or []
    ]

    assert indexes == expected
    assert source.closed


@pytest.mark.asyncio
async def test_nebius_stream_tracks_calls_per_choice() -> None:
    source = _FakeStream(
        [
            _chunk(_opening(0), choice=0),
            _chunk(_arguments(1, "{}"), choice=1),
            _chunk(None, choice=0, finish="tool_calls"),
            _chunk(None, choice=1, finish="tool_calls"),
        ]
    )

    chunks = [chunk async for chunk in await _stream(source)]

    calls = chunks[1].choices[0].delta.tool_calls
    assert calls is not None
    assert calls[0].index == 1


@pytest.mark.asyncio
async def test_nebius_stream_closes_its_source() -> None:
    source = _FakeStream([_chunk(_opening(0))])
    stream = await _stream(source)

    await stream.aclose()  # type: ignore[attr-defined]

    assert source.closed


@pytest.mark.asyncio
async def test_nebius_returns_non_streaming_completion() -> None:
    provider = NebiusProvider(api_key="dummy_key")
    response = OpenAIChatCompletion.model_validate(
        {
            "id": "chatcmpl-nebius",
            "object": "chat.completion",
            "created": 0,
            "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
        }
    )
    with patch.object(provider.client.chat.completions, "create", new=AsyncMock(return_value=response)):
        result = await provider.acompletion(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": "Hi"}])

    assert isinstance(result, ChatCompletion)
    assert result.choices[0].message.content == "Hi"
