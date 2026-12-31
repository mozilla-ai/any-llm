from typing import Any

import pytest

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.types.completion import ChatCompletion, ReasoningEffort
from tests.constants import EXPECTED_PROVIDERS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "reasoning_effort"),
    [
        ("gemini-4-hydrogen", "xhigh"),
        ("gemini-4-carbon", "low"),
        ("gemini-helium", "xhigh"),
    ],
)
async def test_gemini_accepts_thinking_level(
    model: str,
    reasoning_effort: ReasoningEffort,
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    try:
        llm = AnyLLM.create(LLMProvider.GEMINI, **provider_client_config.get(LLMProvider.GEMINI, {}))
    except MissingApiKeyError:
        if LLMProvider.GEMINI in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Gemini API key not provided, skipping")

    result = await llm.acompletion(
        model=model,
        messages=[{"role": "user", "content": "Say hello."}],
        reasoning_effort=reasoning_effort,
        max_tokens=4096,
    )

    assert isinstance(result, ChatCompletion)
    assert result.choices
