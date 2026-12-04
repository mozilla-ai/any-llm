"""Bedrock caches a prompt prefix marked with ``cache_control``, on both the completion and Messages paths."""

from typing import Any
from uuid import uuid4

import pytest

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.types.completion import ChatCompletion
from any_llm.types.messages import MessageResponse
from tests.constants import EXPECTED_PROVIDERS

pytestmark = pytest.mark.asyncio

# Claude takes the native Messages path, so only the completion path reaches Converse for it.
_CACHING_MODELS = ["amazon.nova-lite-v1:0", "us.anthropic.claude-haiku-4-5-20251001-v1:0", "global.amazon.ergo-1.0"]
_BRIDGED_CACHING_MODELS = ["amazon.nova-lite-v1:0", "global.amazon.ergo-1.0"]

# Bedrock does not promise a hit: a request can reach a server that has not seen the prefix and
# write it again. The first call writes; any of the rest reading it passes.
_ATTEMPTS = 4
_QUESTIONS = [f"What is the value for item {i}?" for i in range(_ATTEMPTS)]


def _bedrock(provider_client_config: dict[LLMProvider, dict[str, Any]]) -> AnyLLM:
    try:
        return AnyLLM.create(LLMProvider.BEDROCK, **provider_client_config.get(LLMProvider.BEDROCK, {}))
    except MissingApiKeyError:
        if LLMProvider.BEDROCK in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Bedrock credentials missing")


def _long_system_prompt() -> str:
    # A fresh prefix per run, so the first call writes the cache instead of reading an earlier run's,
    # and long enough to clear every model's minimum cacheable prefix (4096 tokens for Claude Haiku 4.5).
    notes = " ".join(f"Note {i}: the reference value for item {i} is {i * 7}." for i in range(700))
    return f"Run {uuid4()}. You answer questions about these notes in one short sentence. {notes}"


@pytest.mark.parametrize("model", _CACHING_MODELS)
async def test_bedrock_completion_reads_the_cache_a_marked_prefix_wrote(
    model: str, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    llm = _bedrock(provider_client_config)
    system = {
        "role": "system",
        "content": [{"type": "text", "text": _long_system_prompt(), "cache_control": {"type": "ephemeral"}}],
    }

    cached = []
    for question in _QUESTIONS:
        result = await llm.acompletion(
            model=model, max_tokens=200, messages=[system, {"role": "user", "content": question}]
        )
        assert isinstance(result, ChatCompletion)
        assert result.usage is not None
        details = result.usage.prompt_tokens_details
        cached.append(details.cached_tokens if details else 0)
        if len(cached) > 1 and cached[-1]:
            return

    pytest.fail(f"no call after the first read cached tokens: {cached}")


@pytest.mark.parametrize("model", _BRIDGED_CACHING_MODELS)
async def test_bedrock_messages_bridge_reads_the_cache_a_marked_prefix_wrote(
    model: str, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    llm = _bedrock(provider_client_config)
    system = [{"type": "text", "text": _long_system_prompt(), "cache_control": {"type": "ephemeral"}}]

    cached = []
    for question in _QUESTIONS:
        result = await llm.amessages(
            model=model, max_tokens=200, system=system, messages=[{"role": "user", "content": question}]
        )
        assert isinstance(result, MessageResponse)
        cached.append(result.usage.cache_read_input_tokens or 0)
        if len(cached) > 1 and cached[-1]:
            return

    pytest.fail(f"no call after the first read cached tokens: {cached}")


async def test_bedrock_completion_answers_a_marked_assistant_turn_given_as_text_parts(
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    """docs/caching.md puts a breakpoint on a content part, which an assistant turn can carry too."""
    llm = _bedrock(provider_client_config)

    result = await llm.acompletion(
        model="amazon.nova-lite-v1:0",
        max_tokens=200,
        messages=[
            {"role": "user", "content": "Say hello in one word."},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello.", "cache_control": {"type": "ephemeral"}}],
            },
            {"role": "user", "content": "Now say goodbye in one word."},
        ],
    )

    assert isinstance(result, ChatCompletion)
    assert result.choices[0].message.content


async def test_bedrock_model_that_does_not_cache_still_answers_a_marked_prompt(
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    llm = _bedrock(provider_client_config)

    result = await llm.amessages(
        model="openai.gpt-oss-20b-1:0",
        max_tokens=200,
        system=[{"type": "text", "text": "Be terse.", "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": "Say hello."}],
        cache_control={"type": "ephemeral"},
    )

    assert isinstance(result, MessageResponse)
    assert result.content
