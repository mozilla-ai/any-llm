from collections.abc import AsyncIterator
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk as OpenAIChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice as OpenAIChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta as OpenAIChoiceDelta

from any_llm.providers.openai.xml_reasoning import (
    get_chunk_content,
    set_chunk_content,
    set_chunk_reasoning,
    wrap_chunks_with_xml_reasoning,
)
from any_llm.providers.openai.xml_reasoning_utils import convert_chat_completion_chunk_with_xml_reasoning
from any_llm.types.completion import (
    ChatCompletionChunk,
    ChoiceDelta,
    ChunkChoice,
    Reasoning,
)
from any_llm.utils.reasoning import (
    partial_reasoning_tag_suffix_len,
    replay_reasoning_content_as_reasoning,
    strip_extra_content,
)


def _make_chunk(
    content: str | None = None,
    reasoning: Reasoning | None = None,
    finish_reason: Literal["stop", "length"] | None = None,
    role: Literal["assistant"] | None = "assistant",
    extra_content: dict[str, Any] | None = None,
    chunk_id: str = "test-chunk",
) -> ChatCompletionChunk:
    """Create a minimal ChatCompletionChunk for testing."""
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[
            ChunkChoice(
                index=0,
                finish_reason=finish_reason,
                delta=ChoiceDelta(
                    role=role,
                    content=content,
                    reasoning=reasoning,
                    extra_content=extra_content,
                ),
            )
        ],
        created=1234567890,
        model="test-model",
        object="chat.completion.chunk",
    )


def _make_empty_chunk() -> ChatCompletionChunk:
    """Create a ChatCompletionChunk with no choices."""
    return ChatCompletionChunk(
        id="test-chunk-empty",
        choices=[],
        created=1234567890,
        model="test-model",
        object="chat.completion.chunk",
    )


# --- get_chunk_content ---


def test_get_chunk_content_returns_content() -> None:
    chunk = _make_chunk(content="hello")
    assert get_chunk_content(chunk) == "hello"


def test_get_chunk_content_returns_none_when_no_content() -> None:
    chunk = _make_chunk(content=None)
    assert get_chunk_content(chunk) is None


def test_get_chunk_content_returns_none_when_no_choices() -> None:
    chunk = _make_empty_chunk()
    assert get_chunk_content(chunk) is None


# --- set_chunk_content ---


def test_set_chunk_content_sets_value() -> None:
    chunk = _make_chunk(content="old")
    result = set_chunk_content(chunk, "new")
    assert result.choices[0].delta.content == "new"


def test_set_chunk_content_sets_none() -> None:
    chunk = _make_chunk(content="old")
    result = set_chunk_content(chunk, None)
    assert result.choices[0].delta.content is None


# --- set_chunk_reasoning ---


def test_set_chunk_reasoning_sets_value() -> None:
    chunk = _make_chunk(content="answer")
    result = set_chunk_reasoning(chunk, "thinking hard")
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "thinking hard"


def test_set_chunk_reasoning_overwrites_existing() -> None:
    chunk = _make_chunk(reasoning=Reasoning(content="old reasoning"))
    result = set_chunk_reasoning(chunk, "new reasoning")
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "new reasoning"


# --- wrap_chunks_with_xml_reasoning ---


async def _collect_chunks(chunks_iter: AsyncIterator[ChatCompletionChunk]) -> list[ChatCompletionChunk]:
    """Helper to collect all chunks from an async iterator."""
    results: list[ChatCompletionChunk] = []
    async for chunk in chunks_iter:
        results.append(chunk)
    return results


async def _async_iter_chunks(chunks: list[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
    """Create an async iterator from a list of chunks."""
    for chunk in chunks:
        yield chunk


@pytest.mark.asyncio
async def test_wrap_chunks_extracts_reasoning_tags() -> None:
    """Full <think>...</think> in a single chunk is extracted as reasoning."""
    chunks = [_make_chunk(content="<think>Let me think</think>\n\nThe answer is 42.")]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    full_content = ""
    full_reasoning = ""
    for chunk in result:
        if len(chunk.choices) > 0:
            if chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content
            if chunk.choices[0].delta.reasoning:
                full_reasoning += chunk.choices[0].delta.reasoning.content

    assert full_reasoning == "Let me think"
    assert full_content.strip() == "The answer is 42."


@pytest.mark.asyncio
async def test_wrap_chunks_handles_split_tags() -> None:
    """Reasoning tags split across multiple chunks are properly handled."""
    chunks = [
        _make_chunk(content="<th"),
        _make_chunk(content="ink>"),
        _make_chunk(content="Step 1. "),
        _make_chunk(content="Step 2."),
        _make_chunk(content="</think>"),
        _make_chunk(content="\n\nFinal answer."),
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    full_content = ""
    full_reasoning = ""
    for chunk in result:
        if len(chunk.choices) > 0:
            if chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content
            if chunk.choices[0].delta.reasoning:
                full_reasoning += chunk.choices[0].delta.reasoning.content

    assert full_reasoning == "Step 1. Step 2."
    assert full_content.strip() == "Final answer."


@pytest.mark.asyncio
async def test_wrap_chunks_no_reasoning_tags() -> None:
    """Chunks without reasoning tags pass through with content intact."""
    chunks = [
        _make_chunk(content="Hello "),
        _make_chunk(content="world!"),
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    full_content = ""
    for chunk in result:
        if len(chunk.choices) > 0 and chunk.choices[0].delta.content:
            full_content += chunk.choices[0].delta.content

    assert full_content == "Hello world!"


@pytest.mark.asyncio
async def test_wrap_chunks_passes_through_empty_choices() -> None:
    """Chunks with no choices are yielded unchanged."""
    empty = _make_empty_chunk()
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks([empty])))

    assert len(result) == 1
    assert len(result[0].choices) == 0


@pytest.mark.asyncio
async def test_wrap_chunks_passes_through_none_content() -> None:
    """Chunks with None content are yielded unchanged."""
    chunks = [_make_chunk(content=None)]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert len(result) == 1
    assert result[0].choices[0].delta.content is None


@pytest.mark.asyncio
async def test_wrap_chunks_thinking_tag() -> None:
    """The <thinking> tag variant is also extracted."""
    chunks = [_make_chunk(content="<thinking>deep thought</thinking>\n\nResult.")]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    full_content = ""
    full_reasoning = ""
    for chunk in result:
        if len(chunk.choices) > 0:
            if chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content
            if chunk.choices[0].delta.reasoning:
                full_reasoning += chunk.choices[0].delta.reasoning.content

    assert full_reasoning == "deep thought"
    assert full_content.strip() == "Result."


def _accumulate(chunks: list[ChatCompletionChunk]) -> tuple[str, str]:
    """Join the content and reasoning deltas of processed chunks."""
    content = ""
    reasoning = ""
    for chunk in chunks:
        if not chunk.choices:
            continue
        content += chunk.choices[0].delta.content or ""
        if chunk.choices[0].delta.reasoning:
            reasoning += chunk.choices[0].delta.reasoning.content
    return content, reasoning


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parts", "expected_content", "expected_reasoning"),
    [
        (["<think>reasoning</th", "ink>answer"], "answer", "reasoning"),
        (["preface <th", "ink>reasoning</think>answer"], "preface answer", "reasoning"),
        (["preface <thin", "king>reasoning</thinking>answer"], "preface answer", "reasoning"),
        (["a<b <think>reasoning</thin", "k>answer"], "a<b answer", "reasoning"),
        (["<think>a</think>mid <th", "ink>b</think>end"], "mid end", "ab"),
    ],
)
async def test_wrap_chunks_handles_tags_split_after_content(
    parts: list[str],
    expected_content: str,
    expected_reasoning: str,
) -> None:
    """Tags split across chunks are handled even when preceded by other text."""
    chunks = [_make_chunk(content=part) for part in parts]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == (expected_content, expected_reasoning)


@pytest.mark.asyncio
async def test_wrap_chunks_flushes_trailing_partial_opening_tag() -> None:
    """A stream that ends on a partial opening tag still emits the held-back text."""
    chunks = [_make_chunk(content="trailing partial <th")]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == ("trailing partial <th", "")


@pytest.mark.asyncio
async def test_wrap_chunks_preserves_metadata_for_pure_partial_opening_tag() -> None:
    """A source chunk held entirely for EOF flushing keeps its metadata."""
    chunks = [_make_chunk(content="<th", extra_content={"source": "partial"})]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == ("<th", "")
    assert len(result) == 1
    assert result[0].choices[0].delta.role == "assistant"
    assert result[0].choices[0].delta.extra_content == {"source": "partial"}


@pytest.mark.asyncio
async def test_wrap_chunks_flushes_unterminated_reasoning() -> None:
    """A reasoning block with no closing tag is emitted as reasoning, not dropped."""
    chunks = [_make_chunk(content="<think>unterminated "), _make_chunk(content="reasoning")]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == ("", "unterminated reasoning")


@pytest.mark.asyncio
async def test_wrap_chunks_flushes_partial_closing_tag() -> None:
    """A partial closing tag is retained as reasoning when the stream ends."""
    chunks = [_make_chunk(content="<think>reasoning</th")]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == ("", "reasoning</th")


@pytest.mark.asyncio
async def test_wrap_chunks_flushes_before_contentless_terminal_chunk() -> None:
    """Buffered content is emitted before a terminal chunk without content."""
    chunks = [
        _make_chunk(content="prefix <th", extra_content={"source": "content"}),
        _make_chunk(finish_reason="stop", role=None),
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == ("prefix <th", "")
    assert result[-1].choices[0].finish_reason == "stop"
    assert [chunk.choices[0].delta.extra_content for chunk in result if chunk.choices[0].delta.extra_content] == [
        {"source": "content"}
    ]


@pytest.mark.asyncio
async def test_wrap_chunks_flushes_once_when_content_chunk_is_terminal() -> None:
    """A terminal content chunk keeps its metadata while its reasoning is flushed."""
    chunks = [_make_chunk(content="<think>reasoning", finish_reason="length")]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == ("", "reasoning")
    assert len(result) == 1
    assert result[0].choices[0].finish_reason == "length"


@pytest.mark.asyncio
async def test_wrap_chunks_keeps_trailing_metadata_after_terminal_content_chunk() -> None:
    """A metadata-only chunk after a terminal content chunk stays after it."""
    chunks = [
        _make_chunk(content="<think>reasoning", finish_reason="length", chunk_id="terminal"),
        _make_chunk(content=None, role=None, extra_content={"marker": "usage"}, chunk_id="usage"),
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert [chunk.id for chunk in result] == ["terminal", "usage"]
    assert result[0].choices[0].finish_reason == "length"
    assert _accumulate(result) == ("", "reasoning")
    assert result[1].choices[0].delta.extra_content == {"marker": "usage"}


@pytest.mark.asyncio
async def test_wrap_chunks_keeps_trailing_empty_choices_usage_after_terminal_chunk() -> None:
    """An empty-choices usage chunk after a terminal content chunk stays after it."""
    chunks = [
        _make_chunk(content="<think>reasoning", finish_reason="length", chunk_id="terminal"),
        ChatCompletionChunk(
            id="usage",
            choices=[],
            created=1234567890,
            model="test-model",
            object="chat.completion.chunk",
        ),
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert [chunk.id for chunk in result] == ["terminal", "usage"]
    assert result[0].choices[0].finish_reason == "length"
    assert result[1].choices == []
    assert _accumulate(result) == ("", "reasoning")


@pytest.mark.asyncio
async def test_wrap_chunks_keeps_trailing_metadata_after_empty_terminal_chunk() -> None:
    """A metadata-only chunk after an empty terminal chunk stays after it."""
    chunks = [
        _make_chunk(content="<think>r", chunk_id="reasoning"),
        _make_chunk(content=None, role=None, finish_reason="length", chunk_id="terminal"),
        _make_chunk(content=None, role=None, extra_content={"marker": "usage"}, chunk_id="usage"),
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert [chunk.id for chunk in result] == ["reasoning", "reasoning", "terminal", "usage"]
    assert result[2].choices[0].finish_reason == "length"
    assert result[3].choices[0].delta.extra_content == {"marker": "usage"}
    assert _accumulate(result) == ("", "r")


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_content", ["<think>r", None])
async def test_wrap_chunks_delivers_trailing_metadata_before_a_source_error(terminal_content: str | None) -> None:
    """Metadata received after the terminal chunk survives a later source failure."""

    async def failing_source() -> AsyncIterator[ChatCompletionChunk]:
        if terminal_content is None:
            yield _make_chunk(content="<think>r", chunk_id="reasoning")
        yield _make_chunk(content=terminal_content, finish_reason="length", chunk_id="terminal")
        yield _make_chunk(content=None, role=None, extra_content={"marker": "usage"}, chunk_id="usage")
        msg = "connection dropped"
        raise RuntimeError(msg)

    stream = wrap_chunks_with_xml_reasoning(failing_source())
    result = [await anext(stream) for _ in range(2 if terminal_content else 4)]
    with pytest.raises(RuntimeError, match="connection dropped"):
        await anext(stream)

    assert [chunk.id for chunk in result][-2:] == ["terminal", "usage"]
    assert _accumulate(result) == ("", "r")


@pytest.mark.asyncio
async def test_wrap_chunks_does_not_delay_another_choice_after_a_terminal_chunk() -> None:
    """A contentless chunk of a second choice stays ahead of that choice's later text."""
    second_choice = _make_chunk(content=None, role=None, extra_content={"marker": "tool"}, chunk_id="second-tool")
    second_choice.choices[0].index = 1
    second_text = _make_chunk(content="</think>text", chunk_id="second-text")
    second_text.choices[0].index = 1
    chunks = [
        _make_chunk(content="<think>r", chunk_id="reasoning"),
        _make_chunk(content=None, role=None, finish_reason="length", chunk_id="terminal"),
        second_choice,
        second_text,
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert [chunk.id for chunk in result] == ["reasoning", "reasoning", "terminal", "second-tool", "second-text"]


@pytest.mark.asyncio
async def test_wrap_chunks_keeps_the_role_when_a_partial_tag_follows_an_empty_block() -> None:
    chunks = [_make_chunk(content="<think></think><", role="assistant"), _make_chunk(content="b>", role=None)]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert result[0].choices[0].delta.role == "assistant"
    assert _accumulate(result) == ("<b>", "")


@pytest.mark.asyncio
async def test_wrap_chunks_does_not_repeat_a_sibling_choice_on_flush() -> None:
    both = _make_chunk(content="prefix <th")
    sibling = _make_chunk(content="X").choices[0]
    sibling.index = 1
    both.choices.append(sibling)
    chunks = [both, _make_chunk(content=None, role=None, finish_reason="stop")]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    text = {0: "", 1: ""}
    for chunk in result:
        for choice in chunk.choices:
            text[choice.index] += choice.delta.content or ""
    assert text == {0: "prefix <th", 1: "X"}


@pytest.mark.asyncio
async def test_wrap_chunks_parses_interleaved_choices_separately() -> None:
    """A tag split across chunks survives another choice finishing in between."""
    chunks = [
        _make_chunk(content="<think>one</thin", chunk_id="b1"),
        _make_chunk(content="<think>zero", finish_reason="length", chunk_id="a1"),
        _make_chunk(content=None, role=None, extra_content={"marker": "meta"}, chunk_id="b2"),
        _make_chunk(content="k>answer", finish_reason="stop", chunk_id="b3"),
    ]
    for chunk in chunks:
        chunk.choices[0].index = 1 if chunk.id.startswith("b") else 0
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    first = [chunk for chunk in result if chunk.choices[0].index == 0]
    second = [chunk for chunk in result if chunk.choices[0].index == 1]
    assert _accumulate(first) == ("", "zero")
    assert [chunk.choices[0].finish_reason for chunk in first] == ["length"]
    assert _accumulate(second) == ("answer", "one")
    assert second[-1].choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_wrap_chunks_preserves_terminal_metadata_after_partial_tag() -> None:
    """A terminal chunk completing an earlier partial tag keeps its finish reason."""
    chunks = [
        _make_chunk(content="prefix <th"),
        _make_chunk(content="ink>reasoning</think>answer", finish_reason="stop", role=None),
    ]
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert _accumulate(result) == ("prefix answer", "reasoning")
    assert [chunk.choices[0].finish_reason for chunk in result] == [None, "stop"]


@pytest.mark.asyncio
async def test_wrap_chunks_preserves_metadata_order_around_partial_tag() -> None:
    """Metadata chunks stay in order while a partial tag is buffered."""
    chunks = [
        _make_chunk(content="<think", chunk_id="opening"),
        _make_chunk(content=None, role=None, extra_content={"marker": "metadata"}, chunk_id="metadata"),
        _make_chunk(content=">reasoning</think>answer", role=None, chunk_id="content"),
        _make_chunk(content=None, finish_reason="stop", role=None, chunk_id="terminal"),
    ]

    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(chunks)))

    assert [chunk.id for chunk in result] == ["metadata", "content", "terminal"]
    assert _accumulate(result) == ("answer", "reasoning")
    assert result[0].choices[0].delta.extra_content == {"marker": "metadata"}


@pytest.mark.asyncio
async def test_wrap_chunks_aclose_closes_the_source() -> None:
    """Closing the wrapped stream early must close the chunk source underneath it."""
    closed = False

    async def source() -> AsyncIterator[ChatCompletionChunk]:
        nonlocal closed
        try:
            for text in ("one", "two", "three"):
                yield _make_chunk(text)
        finally:
            closed = True

    wrapped = wrap_chunks_with_xml_reasoning(source())
    await anext(wrapped)
    assert not closed
    await wrapped.aclose()  # type: ignore[attr-defined]

    assert closed


@pytest.mark.asyncio
async def test_wrap_chunks_closes_the_source_on_exhaustion_before_the_flush() -> None:
    """Running the source dry closes it, and the held reasoning still flushes afterwards."""
    closed = False

    async def source() -> AsyncIterator[ChatCompletionChunk]:
        nonlocal closed
        try:
            yield _make_chunk("<think>unterminated reasoning")
        finally:
            closed = True

    wrapped = wrap_chunks_with_xml_reasoning(source())
    first = await anext(wrapped)
    flushed = [chunk async for chunk in wrapped]

    assert closed
    assert first.choices[0].delta.content is None
    assert len(flushed) == 1
    assert flushed[0].choices[0].delta.reasoning is not None


@pytest.mark.asyncio
async def test_wrap_chunks_empty_stream_yields_nothing() -> None:
    """No chunks in means no chunks out, including no flush chunk."""
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks([])))

    assert result == []


@pytest.mark.parametrize(
    ("text", "tag_kind", "expected"),
    [
        ("<th", "opening", 3),
        ("preface <th", "opening", 3),
        ("reasoning</th", "closing", 4),
        ("<think>", "opening", 0),
        ("plain text", "opening", 0),
        ("", "opening", 0),
        ("a<b<thin", "opening", 5),
    ],
)
def test_partial_reasoning_tag_suffix_len(
    text: str,
    tag_kind: Literal["opening", "closing"],
    expected: int,
) -> None:
    assert partial_reasoning_tag_suffix_len(text, tag_kind=tag_kind) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("consume_first", [False, True])
async def test_xml_stream_close_is_terminal(consume_first: bool) -> None:
    source = MagicMock()
    source.__aiter__.return_value = [_make_chunk("Hello"), _make_chunk("again")]
    source.aclose = AsyncMock()
    stream = wrap_chunks_with_xml_reasoning(source)
    if consume_first:
        await anext(stream)
    await stream.aclose()  # type: ignore[attr-defined]
    await stream.aclose()  # type: ignore[attr-defined]
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    source.aclose.assert_awaited_once()


def test_replay_reasoning_content_as_reasoning_renames_field_and_drops_extra_content() -> None:
    messages = [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "thought",
            "extra_content": {"anthropic": {"signature": "sig"}},
        }
    ]
    assert replay_reasoning_content_as_reasoning(messages) == [
        {"role": "assistant", "content": None, "reasoning": "thought"}
    ]


def test_replay_reasoning_content_as_reasoning_leaves_other_messages_untouched() -> None:
    message = {"role": "user", "content": "hi"}
    assert replay_reasoning_content_as_reasoning([message])[0] is message


def test_replay_reasoning_content_as_reasoning_drops_extra_content_without_reasoning() -> None:
    messages = [{"role": "assistant", "content": "ok", "extra_content": {"anthropic": {"signature": "sig"}}}]
    assert replay_reasoning_content_as_reasoning(messages) == [{"role": "assistant", "content": "ok"}]


@pytest.mark.parametrize("reasoning_content", ["", None])
def test_replay_reasoning_content_as_reasoning_drops_empty_reasoning_content(reasoning_content: str | None) -> None:
    messages = [{"role": "assistant", "content": "ok", "reasoning_content": reasoning_content}]
    assert replay_reasoning_content_as_reasoning(messages) == [{"role": "assistant", "content": "ok"}]


def test_replay_reasoning_content_as_reasoning_keeps_explicit_reasoning() -> None:
    messages = [{"role": "assistant", "content": "ok", "reasoning": "caller", "reasoning_content": "bridge"}]
    assert replay_reasoning_content_as_reasoning(messages) == [
        {"role": "assistant", "content": "ok", "reasoning": "caller"}
    ]


def test_strip_extra_content_from_message_and_tool_calls() -> None:
    tool_call_object = object()
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "extra_content": {"anthropic": {"signature": "sig"}},
            "tool_calls": [
                {"id": "call_1", "type": "function", "extra_content": {"google": {"thought_signature": "c2ln"}}},
                tool_call_object,
            ],
        }
    ]
    assert strip_extra_content(messages) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function"}, tool_call_object],
        }
    ]
    assert "extra_content" in messages[0]
    assert "extra_content" in messages[0]["tool_calls"][0]


def test_strip_extra_content_only_on_tool_calls() -> None:
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "extra_content": {"google": {"thought_signature": "c2ln"}}}],
        }
    ]
    assert strip_extra_content(messages) == [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]}]


def test_strip_extra_content_returns_untouched_messages_as_same_objects() -> None:
    plain = {"role": "user", "content": "hi"}
    with_tool_calls = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]}
    result = strip_extra_content([plain, with_tool_calls])
    assert result[0] is plain
    assert result[1] is with_tool_calls


def test_strip_extra_content_keeps_listed_namespaces_on_messages_and_tool_calls() -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "ok",
            "extra_content": {"google": {"thought_signature": "bXNn"}, "anthropic": {"signature": "sig"}},
            "tool_calls": [
                {"id": "call_1", "extra_content": {"google": {"thought_signature": "c2ln"}}},
                {"id": "call_2", "extra_content": {"anthropic": {"signature": "sig"}}},
            ],
        }
    ]
    assert strip_extra_content(messages, keep_namespaces=("google",)) == [
        {
            "role": "assistant",
            "content": "ok",
            "extra_content": {"google": {"thought_signature": "bXNn"}},
            "tool_calls": [
                {"id": "call_1", "extra_content": {"google": {"thought_signature": "c2ln"}}},
                {"id": "call_2"},
            ],
        }
    ]


def test_strip_extra_content_returns_fully_kept_message_as_same_object() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "extra_content": {"google": {"thought_signature": "bXNn"}},
        "tool_calls": [{"id": "call_1", "extra_content": {"google": {"thought_signature": "c2ln"}}}],
    }
    assert strip_extra_content([message], keep_namespaces=("google",))[0] is message


@pytest.mark.parametrize("extra_content", [{}, None, "not-a-dict"])
def test_strip_extra_content_drops_empty_or_malformed_side_channel(extra_content: object) -> None:
    messages: list[dict[str, Any]] = [{"role": "assistant", "content": "ok", "extra_content": extra_content}]
    assert strip_extra_content(messages, keep_namespaces=("google",)) == [{"role": "assistant", "content": "ok"}]


def _openai_chunk(content: str, chunk_id: str) -> OpenAIChatCompletionChunk:
    return OpenAIChatCompletionChunk(
        id=chunk_id,
        choices=[
            OpenAIChunkChoice(
                finish_reason=None,
                index=0,
                delta=OpenAIChoiceDelta(role="assistant", content=content),
            )
        ],
        created=1234567890,
        model="test-model",
        object="chat.completion.chunk",
    )


@pytest.mark.asyncio
async def test_chunk_converter_keeps_unclosed_think_for_later_deltas() -> None:
    """Stateless chunk conversion must not strip a lone opening tag (issue #1671 review)."""
    converted = [
        convert_chat_completion_chunk_with_xml_reasoning(_openai_chunk(content, f"c{index}"))
        for index, content in enumerate(("<think>", "one", "</think>answer"))
    ]

    assert converted[0].choices[0].delta.content == "<think>"
    assert converted[0].choices[0].delta.reasoning is None
    assert converted[1].choices[0].delta.content == "one"
    assert converted[2].choices[0].delta.content == "</think>answer"

    # With the opening tag preserved, the stateful parser still matches a complete message.
    result = await _collect_chunks(wrap_chunks_with_xml_reasoning(_async_iter_chunks(converted)))
    assert _accumulate(result) == ("answer", "one")
