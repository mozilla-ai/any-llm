"""Nebius Token Factory: OpenAI-compatible, with a repair for streamed tool-call indexes."""

from collections.abc import AsyncIterator

from openai._streaming import AsyncStream
from openai.types.chat.chat_completion import ChatCompletion as OpenAIChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk as OpenAIChatCompletionChunk
from typing_extensions import override

from any_llm.providers.openai.base import BaseOpenAIProvider
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk
from any_llm.utils.aio import aclose_quietly


class _ToolCallIndexRepairStream(AsyncIterator[ChatCompletionChunk]):
    """Move misnumbered tool-call argument deltas back onto the call they belong to.

    Nebius can send the last part of a ``gpt-oss-120b`` call's arguments under the next
    index, with no id or name. Only repair argument fragments at that adjacent index
    if it has not already opened a separate call in the same choice.
    """

    def __init__(self, chunks: AsyncIterator[ChatCompletionChunk]) -> None:
        self._chunks = chunks
        self._opened: set[tuple[int, int]] = set()
        self._last_opened: dict[int, int] = {}

    @override
    async def __anext__(self) -> ChatCompletionChunk:
        chunk = await anext(self._chunks)
        for choice in chunk.choices:
            for call in choice.delta.tool_calls or []:
                if call.id or (call.function and call.function.name):
                    self._opened.add((choice.index, call.index))
                    self._last_opened[choice.index] = call.index
                elif call.function and call.function.arguments and (choice.index, call.index) not in self._opened:
                    last = self._last_opened.get(choice.index)
                    if last is not None and call.index == last + 1:
                        call.index = last
        return chunk

    async def aclose(self) -> None:
        await aclose_quietly(self._chunks)


class NebiusProvider(BaseOpenAIProvider):
    API_BASE = "https://api.tokenfactory.nebius.com/v1"
    ENV_API_KEY_NAME = "NEBIUS_API_KEY"
    ENV_API_BASE_NAME = "NEBIUS_API_BASE"
    PROVIDER_NAME = "nebius"
    PROVIDER_DOCUMENTATION_URL = "https://docs.tokenfactory.nebius.com/"

    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = True
    SUPPORTS_MODERATION = True
    SUPPORTS_RESPONSES = True
    SUPPORTS_BATCH = False
    SUPPORTS_IMAGE_GENERATION = False
    SUPPORTS_RERANK = False

    @override
    def _convert_completion_response_async(
        self, response: OpenAIChatCompletion | AsyncStream[OpenAIChatCompletionChunk]
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        converted = super()._convert_completion_response_async(response)
        if isinstance(converted, ChatCompletion):
            return converted
        return _ToolCallIndexRepairStream(converted)
