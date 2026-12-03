"""Bedrock replays an assistant turn whose content is OpenAI content parts, not a string."""

from typing import Any

import pytest

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from tests.constants import EXPECTED_PROVIDERS

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("provider", [LLMProvider.BEDROCK])]


async def test_bedrock_answers_a_replayed_assistant_turn_given_as_text_parts(
    provider: LLMProvider,
    provider_model_map: dict[LLMProvider, str],
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    """LiteLLM and OpenRouter send assistant content as text parts; Converse needs one block per part."""
    try:
        llm = AnyLLM.create(provider, **provider_client_config.get(provider, {}))
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Bedrock credentials missing")

    result = await llm.acompletion(
        model=provider_model_map[provider],
        max_tokens=100,
        messages=[
            {"role": "user", "content": "Say hello in one word."},
            {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]},
            {"role": "user", "content": "Now say goodbye in one word."},
        ],
    )

    assert result.choices[0].message.content
