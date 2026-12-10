from collections.abc import Awaitable
from typing import Any, TypeVar

import pytest

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage
from tests.constants import EXPECTED_PROVIDERS

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("provider", [LLMProvider.BEDROCK])]

GROK_MODELS = ["us.xai.grok-4.6", "us.xai.grok-4.7"]
PROMPT: list[dict[str, Any] | ChatCompletionMessage] = [
    {"role": "user", "content": "What is 17 * 23? Answer with the number only."}
]

T = TypeVar("T")


def _client(provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]) -> AnyLLM:
    try:
        return AnyLLM.create(provider, **provider_client_config.get(provider, {}))
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Bedrock credentials missing")


async def _call(request: Awaitable[T]) -> T:
    """Skip when the account has not been granted the Grok models, which Bedrock reports as AccessDeniedException."""
    try:
        return await request
    except Exception as e:
        if "AccessDeniedException" in str(e) or "AccessDeniedException" in str(e.__cause__):
            pytest.skip(f"This AWS account has no access to Grok on Bedrock (AccessDeniedException): {e}")
        raise


@pytest.mark.parametrize("model", GROK_MODELS)
@pytest.mark.parametrize("effort", ["low", "xhigh"])
async def test_grok_takes_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]], model: str, effort: str
) -> None:
    result = await _call(
        _client(provider, provider_client_config).acompletion(
            model=model, messages=PROMPT, reasoning_effort=effort, max_tokens=4000
        )
    )

    assert isinstance(result, ChatCompletion)
    assert "391" in (result.choices[0].message.content or "")


@pytest.mark.parametrize("model", GROK_MODELS)
async def test_grok_streams_with_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]], model: str
) -> None:
    stream = await _call(
        _client(provider, provider_client_config).acompletion(
            model=model, messages=PROMPT, reasoning_effort="medium", max_tokens=4000, stream=True
        )
    )

    assert not isinstance(stream, ChatCompletion)
    content = "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])
    assert "391" in content


@pytest.mark.parametrize("model", GROK_MODELS)
async def test_grok_validates_the_effort_in_its_reasoning_object(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]], model: str
) -> None:
    """A level Grok has no name for is refused here, so Bedrock reads this field rather than ignoring it.

    The flat `reasoning_effort` key is accepted and ignored, so passing only shows that a request
    went through; this shows the level reaches the model.
    """
    client = _client(provider, provider_client_config)
    with pytest.raises(Exception, match=r"(?i)effort|supported values"):
        await _call(
            client.acompletion(
                model=model,
                messages=PROMPT,
                max_tokens=4000,
                additionalModelRequestFields={"reasoning": {"effort": "not-a-level"}},
            )
        )
