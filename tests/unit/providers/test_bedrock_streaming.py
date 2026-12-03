import asyncio
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import pytest
from botocore.exceptions import EventStreamError

from any_llm.exceptions import ProviderError, RateLimitError
from any_llm.providers.bedrock import BedrockProvider
from any_llm.types.completion import ChatCompletionChunk

MODEL = "amazon.nova-lite-v1:0"


class _FakeEventStream:
    """Stands in for botocore's ``EventStream``: iterable once, and closable."""

    def __init__(self, events: list[dict[str, Any]], error: Exception | None = None) -> None:
        self._events = events
        self._error = error
        self.read_threads: list[int] = []
        self.closed = False

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for event in self._events:
            self.read_threads.append(threading.get_ident())
            yield event
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self.closed = True


def _text(text: str) -> dict[str, Any]:
    return {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": text}}}


_STOP = {"messageStop": {"stopReason": "end_turn"}}


async def _open_stream(
    event_stream: _FakeEventStream, response_metadata: dict[str, Any] | None = None
) -> AsyncIterator[ChatCompletionChunk]:
    client = Mock()
    client.converse_stream.return_value = {"stream": event_stream, "ResponseMetadata": response_metadata or {}}
    provider = BedrockProvider(client=client, unified_exceptions=True)
    stream = await provider.acompletion(model=MODEL, messages=[{"role": "user", "content": "Hello"}], stream=True)
    assert isinstance(stream, AsyncIterator)
    return stream


async def _next_chunk(stream: AsyncIterator[ChatCompletionChunk]) -> ChatCompletionChunk:
    return await anext(stream)


@pytest.mark.asyncio
async def test_converse_stream_reads_each_event_off_the_event_loop_on_demand() -> None:
    event_stream = _FakeEventStream([_text("first"), _text("second"), _STOP])
    stream = await _open_stream(event_stream)

    assert event_stream.read_threads == []
    first = await anext(stream)
    assert first.choices[0].delta.content == "first"
    assert len(event_stream.read_threads) == 1
    assert event_stream.read_threads[0] != threading.get_ident()

    rest = [chunk async for chunk in stream]
    assert [chunk.choices[0].delta.content for chunk in rest] == ["second", None]
    assert event_stream.closed


@pytest.mark.asyncio
async def test_converse_stream_keeps_tool_indices_and_skips_unknown_events() -> None:
    event_stream = _FakeEventStream(
        [
            {"unknownEvent": {}},
            _text("hello"),
            {"contentBlockStart": {"contentBlockIndex": 3, "start": {"toolUse": {"toolUseId": "a", "name": "one"}}}},
            {"contentBlockDelta": {"contentBlockIndex": 3, "delta": {"toolUse": {"input": "{}"}}}},
            {"contentBlockStart": {"contentBlockIndex": 7, "start": {"toolUse": {"toolUseId": "b", "name": "two"}}}},
            {"contentBlockDelta": {"contentBlockIndex": 7, "delta": {"toolUse": {"input": '{"x":1}'}}}},
            _STOP,
        ]
    )
    stream = await _open_stream(event_stream)
    chunks = [chunk async for chunk in stream]

    assert chunks[0].choices[0].delta.content == "hello"
    tool_calls = [chunk.choices[0].delta.tool_calls for chunk in chunks[1:]]
    assert [calls[0].index for calls in tool_calls if calls] == [0, 0, 1, 1]
    # A client joins a call's deltas by id, so only the first delta names the call, as OpenAI streams it.
    assert [calls[0].id for calls in tool_calls if calls] == ["a", None, "b", None]
    assert [calls[0].function.name for calls in tool_calls if calls and calls[0].function] == ["one", None, "two", None]
    assert event_stream.closed


@pytest.mark.asyncio
async def test_converse_stream_chunks_share_the_aws_request_id_and_a_creation_time() -> None:
    """AWS puts no id in the chunks, so each one used to get its own, which broke grouping a stream by id."""
    event_stream = _FakeEventStream(
        [
            {"messageStart": {"role": "assistant"}},
            _text("hi"),
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {}}},
        ]
    )
    stream = await _open_stream(event_stream, {"RequestId": "req-1"})
    chunks = [chunk async for chunk in stream]

    assert {chunk.id for chunk in chunks} == {"req-1"}
    assert len({chunk.created for chunk in chunks}) == 1
    assert chunks[0].created > 0


@pytest.mark.asyncio
async def test_converse_stream_reports_usage_on_a_chunk_with_no_choices() -> None:
    """The usage arrives after the finish, on a chunk of its own with no choices, as OpenAI sends it."""
    event_stream = _FakeEventStream(
        [
            _text("hi"),
            {"messageStop": {"stopReason": "max_tokens"}},
            {"metadata": {"usage": {"inputTokens": 18, "outputTokens": 5, "totalTokens": 23}, "metrics": {}}},
        ]
    )
    stream = await _open_stream(event_stream)
    chunks = [chunk async for chunk in stream]

    finish, usage = chunks[-2:]
    assert finish.choices[0].finish_reason == "length"
    assert finish.usage is None
    assert usage.choices == []
    assert usage.usage is not None
    assert (usage.usage.prompt_tokens, usage.usage.completion_tokens, usage.usage.total_tokens) == (18, 5, 23)


@pytest.mark.asyncio
async def test_converse_stream_raises_when_it_ends_before_message_stop() -> None:
    event_stream = _FakeEventStream([{"messageStart": {"role": "assistant"}}, _text("Hi")])
    stream = await _open_stream(event_stream)

    assert [(await anext(stream)).choices[0].delta.content for _ in range(2)] == ["", "Hi"]
    with pytest.raises(ProviderError, match=r"finish_reason for choice\(s\) \[0\]"):
        await anext(stream)
    assert event_stream.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        [_text("Hi"), _STOP],
        [_text("Hi"), _STOP, _text("Hi")],
        [_text("Hi"), _STOP, {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}}],
        [],
    ],
    ids=["finished", "choice-repeated-after-finish", "trailing-usage-only", "empty"],
)
async def test_converse_stream_ends_normally(events: list[dict[str, Any]]) -> None:
    stream = await _open_stream(_FakeEventStream(events))

    assert len([chunk async for chunk in stream]) == len(events)


@pytest.mark.asyncio
async def test_converse_stream_error_is_converted_and_closes_the_stream() -> None:
    error = EventStreamError(  # type: ignore[no-untyped-call]
        {"Error": {"Code": "ThrottlingException", "Message": "Too many requests"}}, "ConverseStream"
    )
    event_stream = _FakeEventStream([_text("first")], error=error)
    stream = await _open_stream(event_stream)

    await anext(stream)
    with pytest.raises(RateLimitError) as raised:
        await anext(stream)

    assert raised.value.original_exception is error
    assert event_stream.closed


@pytest.mark.asyncio
async def test_converse_stream_closed_early_closes_the_bedrock_stream() -> None:
    event_stream = _FakeEventStream([_text("first"), _text("second")])

    stream = cast("AsyncGenerator[ChatCompletionChunk]", BedrockProvider._stream_converse(event_stream, MODEL, "req-1"))
    await anext(stream)
    await stream.aclose()

    assert len(event_stream.read_threads) == 1
    assert event_stream.closed


@pytest.mark.asyncio
async def test_converse_stream_does_not_block_the_event_loop() -> None:
    release = threading.Event()
    reading = threading.Event()

    def blocking_events() -> Iterator[dict[str, Any]]:
        reading.set()
        assert release.wait(5)
        yield _text("late")

    event_stream = MagicMock()
    event_stream.__iter__.return_value = blocking_events()
    stream = BedrockProvider._stream_converse(event_stream, MODEL, "req-1")
    read = asyncio.create_task(_next_chunk(stream))

    while not reading.is_set():  # noqa: ASYNC110
        await asyncio.sleep(0.001)
    assert not read.done()
    release.set()

    assert (await read).choices[0].delta.content == "late"


def test_converse_sync_stream_closes_the_bedrock_stream() -> None:
    event_stream = _FakeEventStream([_text("first"), _text("second"), _STOP])
    client = Mock()
    client.converse_stream.return_value = {"stream": event_stream}

    stream = BedrockProvider(client=client).completion(
        model=MODEL, messages=[{"role": "user", "content": "Hello"}], stream=True
    )
    chunks = list(stream)

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["first", "second", None]
    assert event_stream.closed
