from typing import Any

import pytest

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage
from tests.constants import EXPECTED_PROVIDERS

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("provider", [LLMProvider.BEDROCK])]

NOVA_2_LITE_MODEL = "us.amazon.nova-2-lite-v1:0"
PROMPT: list[dict[str, Any] | ChatCompletionMessage] = [
    {"role": "user", "content": "What is 17 * 23? Answer with the number only."}
]


def _client(provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]) -> AnyLLM:
    try:
        return AnyLLM.create(provider, **provider_client_config.get(provider, {}))
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Bedrock credentials missing")


@pytest.mark.parametrize("effort", ["low", "medium"])
async def test_nova_2_lite_takes_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]], effort: str
) -> None:
    result = await _client(provider, provider_client_config).acompletion(
        model=NOVA_2_LITE_MODEL, messages=PROMPT, reasoning_effort=effort, max_tokens=4000
    )

    assert isinstance(result, ChatCompletion)
    assert "391" in (result.choices[0].message.content or "")
    assert result.choices[0].message.reasoning is not None


async def test_nova_2_lite_takes_high_reasoning_effort_beside_a_token_limit_and_temperature(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """Bedrock refuses these at high effort, so they are left out rather than sent."""
    result = await _client(provider, provider_client_config).acompletion(
        model=NOVA_2_LITE_MODEL, messages=PROMPT, reasoning_effort="high", max_tokens=4000, temperature=0.5, top_p=0.9
    )

    assert isinstance(result, ChatCompletion)
    assert "391" in (result.choices[0].message.content or "")


async def test_nova_2_lite_streams_with_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    stream = await _client(provider, provider_client_config).acompletion(
        model=NOVA_2_LITE_MODEL, messages=PROMPT, reasoning_effort="low", max_tokens=4000, stream=True
    )

    assert not isinstance(stream, ChatCompletion)
    content = "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])
    assert "391" in content
