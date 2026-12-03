from unittest.mock import AsyncMock, patch

import pytest

from any_llm.any_llm import AnyLLM
from any_llm.constants import LLMProvider, ProviderTier, get_provider_tier
from any_llm.exceptions import MissingApiKeyError, UnsupportedParameterError
from any_llm.providers.registry import get_registry_config, get_registry_provider_class
from any_llm.providers.verda import VerdaProvider as ShimVerdaProvider

VerdaProvider = get_registry_provider_class("verda")


def test_provider_metadata() -> None:
    provider = VerdaProvider(api_key="test-api-key")
    assert provider.PROVIDER_NAME == "verda"
    assert provider.API_BASE == "https://inference.verda.com/v1"
    assert provider.ENV_API_KEY_NAME == "VERDA_API_KEY"
    assert provider.ENV_API_BASE_NAME == "VERDA_API_BASE"
    assert provider.PROVIDER_DOCUMENTATION_URL == "https://docs.verda.com/inference/"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERDA_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError):
        VerdaProvider()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERDA_API_KEY", "env-key")
    provider = VerdaProvider()
    assert provider._verify_and_set_api_key(None) == "env-key"


def test_explicit_api_key_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERDA_API_KEY", "env-key")
    provider = VerdaProvider(api_key="explicit-key")
    assert provider._verify_and_set_api_key("explicit-key") == "explicit-key"


def test_api_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERDA_API_BASE", "https://proxy.internal/v1")
    provider = VerdaProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) == "https://proxy.internal/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://proxy.internal/v1"


def test_api_base_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERDA_API_BASE", raising=False)
    provider = VerdaProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) is None
    assert str(provider.client.base_url).rstrip("/") == "https://inference.verda.com/v1"


def test_explicit_api_base_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERDA_API_BASE", "https://proxy.internal/v1")
    provider = VerdaProvider(api_key="test-api-key", api_base="https://explicit.example/v1")
    assert provider._resolve_api_base("https://explicit.example/v1") == "https://explicit.example/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://explicit.example/v1"


def test_capability_flags() -> None:
    assert VerdaProvider.SUPPORTS_COMPLETION
    assert VerdaProvider.SUPPORTS_COMPLETION_STREAMING
    assert VerdaProvider.SUPPORTS_COMPLETION_REASONING
    assert VerdaProvider.SUPPORTS_COMPLETION_IMAGE
    assert VerdaProvider.SUPPORTS_LIST_MODELS
    assert VerdaProvider.SUPPORTS_RESPONSES
    assert not VerdaProvider.SUPPORTS_COMPLETION_N
    assert not VerdaProvider.SUPPORTS_COMPLETION_PDF
    assert not VerdaProvider.SUPPORTS_EMBEDDING
    assert not VerdaProvider.SUPPORTS_MODERATION
    assert not VerdaProvider.SUPPORTS_BATCH
    assert not VerdaProvider.SUPPORTS_IMAGE_GENERATION
    assert not VerdaProvider.SUPPORTS_RERANK


@pytest.mark.asyncio
async def test_completion_refuses_more_than_one_choice() -> None:
    # https://docs.verda.com/inference/openai-compatibility/#request-parameters: n must be 1.
    provider = VerdaProvider(api_key="test-api-key")
    with (
        patch.object(provider, "_acompletion", new=AsyncMock()) as mock_ac,
        pytest.raises(UnsupportedParameterError, match="'n' is not supported for verda"),
    ):
        await provider.acompletion(model="glm-5-4", messages=[{"role": "user", "content": "Hi"}], n=2)

    mock_ac.assert_not_called()


def test_registered_in_registry_and_loader() -> None:
    assert get_registry_config("verda") is not None
    assert AnyLLM.get_provider_class("verda") is VerdaProvider
    assert "verda" in AnyLLM.get_supported_providers()
    # The enum member (for the integration matrix) takes it out of the registry-only names.
    assert "verda" not in AnyLLM.get_registry_provider_names()
    assert LLMProvider("verda") is LLMProvider.VERDA


def test_import_shim_returns_registry_class() -> None:
    assert ShimVerdaProvider is VerdaProvider


def test_verified_tier() -> None:
    assert get_provider_tier("verda") is ProviderTier.VERIFIED
