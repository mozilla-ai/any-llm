"""A real Ollama server accepts content parts on system and assistant messages.

The unit tests stop at a mocked client, so only these tests prove that the converted
messages, images included, are accepted on the wire. Images are sent on assistant
messages only: Ollama 0.40.25 with gemma4 answers 400 to an image on a system message.

Requires a reachable Ollama host.
"""

import base64
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from any_llm import AnyLLM, LLMProvider
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from tests.constants import EXPECTED_PROVIDERS

_LOGO = Path(__file__).parent.parent / "assets" / "any-llm-logo.png"


async def _assert_ollama_answers(
    model: str, messages: list[dict[str, Any] | ChatCompletionMessage], stream: bool
) -> None:
    llm = AnyLLM.create(LLMProvider.OLLAMA)

    try:
        result = await llm.acompletion(model=model, messages=messages, stream=stream)
        if stream:
            assert isinstance(result, AsyncIterator)
            chunks = [chunk async for chunk in result]
            assert chunks
            assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
        else:
            assert isinstance(result, ChatCompletion)
            assert result.choices
    except (ConnectionError, httpx.ConnectError):
        if LLMProvider.OLLAMA in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Local Ollama host is not set up, skipping")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_ollama_accepts_text_parts_on_system_and_assistant(
    stream: bool, provider_model_map: dict[LLMProvider, str]
) -> None:
    messages: list[dict[str, Any] | ChatCompletionMessage] = [
        {"role": "system", "content": [{"type": "text", "text": "Answer briefly."}]},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}]},
        {"role": "user", "content": "What time is it?"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Let me check."}],
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "12:30"},
    ]

    await _assert_ollama_answers(provider_model_map[LLMProvider.OLLAMA], messages, stream)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_ollama_accepts_an_image_on_assistant(
    stream: bool, provider_image_model_map: dict[LLMProvider, str]
) -> None:
    image = {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{base64.b64encode(_LOGO.read_bytes()).decode()}"},
    }
    messages: list[dict[str, Any] | ChatCompletionMessage] = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "Here it is again."}, image]},
        {"role": "user", "content": "Describe it in a few words."},
    ]

    await _assert_ollama_answers(provider_image_model_map[LLMProvider.OLLAMA], messages, stream)
