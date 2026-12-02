from typing import Any

import pytest

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError, UnsupportedParameterError
from any_llm.types.completion import ChatCompletion
from any_llm.types.messages import MessageResponse, TextBlock
from tests.constants import EXPECTED_PROVIDERS

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("provider", [LLMProvider.BEDROCK])]

ERGO_MODEL = "global.amazon.ergo-1.0"


def _client(provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]) -> AnyLLM:
    try:
        return AnyLLM.create(provider, **provider_client_config.get(provider, {}))
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Bedrock credentials missing")


async def test_ergo_takes_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 2 + 2? Answer with the number only."}],
        reasoning_effort="low",
        max_tokens=8192,
    )

    assert isinstance(result, ChatCompletion)
    assert "4" in (result.choices[0].message.content or "")


async def test_ergo_streams_with_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    stream = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 2 + 2? Answer with the number only."}],
        reasoning_effort="low",
        max_tokens=8192,
        stream=True,
    )

    content = "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])
    assert "4" in content


async def test_ergo_takes_output_config_effort_through_the_messages_api(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """A Messages client asking for effort reaches Ergo as its own reasoning field."""
    response = await _client(provider, provider_client_config).amessages(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 2 + 2? Answer with the number only."}],
        max_tokens=8192,
        output_format={"effort": "low"},
    )

    assert isinstance(response, MessageResponse)
    answer = "".join(block.text for block in response.content if isinstance(block, TextBlock))
    assert "4" in answer


async def test_ergo_refuses_an_effort_it_has_no_level_for(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """Ergo has no "minimal" level, so the request is refused here rather than sent and rejected upstream."""
    with pytest.raises(UnsupportedParameterError, match="reasoning_effort 'minimal'"):
        await _client(provider, provider_client_config).acompletion(
            model=ERGO_MODEL,
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            reasoning_effort="minimal",
            max_tokens=8192,
        )
