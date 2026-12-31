"""XML Reasoning parsing support for OpenAI-compatible providers.

This module provides an intermediate base class and helper functions for providers
that need to extract reasoning content from XML tags (e.g., <think>, <thinking>)
rather than using native reasoning fields.
"""

from collections.abc import AsyncIterator, Callable

from openai._streaming import AsyncStream
from openai.types.chat.chat_completion import ChatCompletion as OpenAIChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk as OpenAIChatCompletionChunk
from typing_extensions import override

from any_llm.providers.openai.base import BaseOpenAIProvider
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, Reasoning
from any_llm.utils.aio import aclose_quietly
from any_llm.utils.reasoning import process_streaming_reasoning_chunks


def get_chunk_content(chunk: ChatCompletionChunk) -> str | None:
    """Extract content from a ChatCompletionChunk."""
    return chunk.choices[0].delta.content if len(chunk.choices) > 0 else None


def set_chunk_content(chunk: ChatCompletionChunk, content: str | None) -> ChatCompletionChunk:
    """Set content on a ChatCompletionChunk."""
    chunk.choices[0].delta.content = content
    return chunk


def set_chunk_reasoning(chunk: ChatCompletionChunk, reasoning: str) -> ChatCompletionChunk:
    """Set reasoning on a ChatCompletionChunk."""
    chunk.choices[0].delta.reasoning = Reasoning(content=reasoning)
    return chunk


def is_terminal_chunk(chunk: ChatCompletionChunk) -> bool:
    """Return whether a chunk carries a terminal finish reason."""
    return bool(chunk.choices and chunk.choices[0].finish_reason)


def get_chunk_choice_index(chunk: ChatCompletionChunk) -> int:
    """Return the index of the choice a chunk belongs to."""
    return chunk.choices[0].index if chunk.choices else 0


def clear_chunk_stream_metadata(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
    """Remove metadata that must not be repeated on a synthetic flush chunk."""
    if not chunk.choices:
        return chunk

    # The other choices' deltas already went out with the original chunk.
    chunk.choices = chunk.choices[:1]
    choice = chunk.choices[0]
    choice.finish_reason = None
    choice.logprobs = None
    choice.delta.function_call = None
    choice.delta.refusal = None
    choice.delta.reasoning = None
    choice.delta.role = None
    choice.delta.tool_calls = None
    choice.delta.extra_content = None
    chunk.moderation = None
    chunk.service_tier = None
    chunk.system_fingerprint = None
    chunk.usage = None
    return chunk


def wrap_chunks_with_xml_reasoning(
    chunks: AsyncIterator[ChatCompletionChunk],
    get_content: Callable[[ChatCompletionChunk], str | None] = get_chunk_content,
) -> AsyncIterator[ChatCompletionChunk]:
    """Wrap a chunk iterator to extract reasoning from XML tags.

    This helper is useful for providers that don't inherit from XMLReasoningOpenAIProvider
    but still need XML reasoning extraction (e.g., HuggingFace which has a different base class).

    Args:
        chunks: Async iterator of ChatCompletionChunk objects
        get_content: Returns the content to parse; a chunk it returns None for passes through unchanged

    Returns:
        Async iterator with XML reasoning tags extracted and converted to Reasoning objects
    """
    return _XMLReasoningStream(chunks, get_content)


class _XMLReasoningStream(AsyncIterator[ChatCompletionChunk]):
    """Own both iterators so closing before the reasoning generator starts releases its source."""

    def __init__(
        self,
        chunks: AsyncIterator[ChatCompletionChunk],
        get_content: Callable[[ChatCompletionChunk], str | None],
    ) -> None:
        self._chunks = chunks
        self._iterator = process_streaming_reasoning_chunks(
            chunks,
            get_content=get_content,
            set_content=set_chunk_content,
            set_reasoning=set_chunk_reasoning,
            is_terminal=is_terminal_chunk,
            clear_stream_metadata=clear_chunk_stream_metadata,
            get_choice_index=get_chunk_choice_index,
        )
        self._started = False
        self._closed = False

    @override
    async def __anext__(self) -> ChatCompletionChunk:
        if self._closed:
            raise StopAsyncIteration
        self._started = True
        try:
            return await anext(self._iterator)
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await aclose_quietly(self._iterator)
            # Once started, the reasoning generator closes its source in its finally block.
            if not self._started:
                await aclose_quietly(self._chunks)


class XMLReasoningOpenAIProvider(BaseOpenAIProvider):
    """Base provider for OpenAI-compatible services that need XML reasoning extraction.

    This class extends BaseOpenAIProvider to add XML reasoning tag parsing for
    providers whose upstream APIs embed reasoning in XML tags (e.g., <think>, <thinking>)
    rather than using native reasoning fields.

    Providers that need this behavior should inherit from this class instead of
    BaseOpenAIProvider. They will automatically get:
    - Streaming: XML tags extracted and converted to Reasoning objects in real-time
    - Non-streaming: Use the shared utils in xml_reasoning_utils.py for conversion

    Subclasses should still override `_convert_completion_response` and
    `_convert_completion_chunk_response` to use the XML-aware conversion utilities.
    """

    SUPPORTS_COMPLETION_REASONING = True

    @override
    def _convert_completion_response_async(
        self, response: OpenAIChatCompletion | AsyncStream[OpenAIChatCompletionChunk]
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        """Convert completion response with XML reasoning extraction for streaming."""
        converted = super()._convert_completion_response_async(response)
        if isinstance(converted, ChatCompletion):
            return converted

        return wrap_chunks_with_xml_reasoning(converted)
