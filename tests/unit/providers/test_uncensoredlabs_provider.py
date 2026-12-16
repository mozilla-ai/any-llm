import pytest

from any_llm.any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.providers.registry import get_registry_config, get_registry_provider_class

UncensoredlabsProvider = get_registry_provider_class("uncensoredlabs")


def test_provider_metadata() -> None:
    provider = UncensoredlabsProvider(api_key="test-api-key")
    assert provider.PROVIDER_NAME == "uncensoredlabs"
    assert provider.API_BASE == "https://uncensoredlabs.dev/v1"
    assert provider.ENV_API_KEY_NAME == "UNCENSOREDLABS_API_KEY"
    assert provider.ENV_API_BASE_NAME == "UNCENSOREDLABS_API_BASE"
    assert provider.PROVIDER_DOCUMENTATION_URL == "https://uncensoredlabs.dev/docs"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # UncensoredLabs is a hosted, keyed API: constructing without a key must fail.
    monkeypatch.delenv("UNCENSOREDLABS_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError):
        UncensoredlabsProvider()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "env-key")
    provider = UncensoredlabsProvider()
    assert provider._verify_and_set_api_key(None) == "env-key"


def test_explicit_api_key_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "env-key")
    provider = UncensoredlabsProvider(api_key="explicit-key")
    assert provider._verify_and_set_api_key("explicit-key") == "explicit-key"


def test_api_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_BASE", "https://proxy.internal/v1")
    provider = UncensoredlabsProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) == "https://proxy.internal/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://proxy.internal/v1"


def test_api_base_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNCENSOREDLABS_API_BASE", raising=False)
    provider = UncensoredlabsProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) is None
    assert str(provider.client.base_url).rstrip("/") == "https://uncensoredlabs.dev/v1"


def test_explicit_api_base_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNCENSOREDLABS_API_BASE", "https://proxy.internal/v1")
    provider = UncensoredlabsProvider(api_key="test-api-key", api_base="https://explicit.example/v1")
    assert provider._resolve_api_base("https://explicit.example/v1") == "https://explicit.example/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://explicit.example/v1"


def test_capability_flags() -> None:
    assert UncensoredlabsProvider.SUPPORTS_COMPLETION
    assert UncensoredlabsProvider.SUPPORTS_COMPLETION_STREAMING
    assert UncensoredlabsProvider.SUPPORTS_COMPLETION_REASONING
    assert UncensoredlabsProvider.SUPPORTS_COMPLETION_IMAGE
    assert UncensoredlabsProvider.SUPPORTS_LIST_MODELS
    assert UncensoredlabsProvider.SUPPORTS_RESPONSES
    assert not UncensoredlabsProvider.SUPPORTS_COMPLETION_PDF
    assert not UncensoredlabsProvider.SUPPORTS_EMBEDDING
    assert not UncensoredlabsProvider.SUPPORTS_MODERATION
    assert not UncensoredlabsProvider.SUPPORTS_BATCH
    assert not UncensoredlabsProvider.SUPPORTS_IMAGE_GENERATION
    assert not UncensoredlabsProvider.SUPPORTS_RERANK


def test_registered_in_registry_and_loader() -> None:
    assert get_registry_config("uncensoredlabs") is not None
    assert AnyLLM.get_provider_class("uncensoredlabs") is UncensoredlabsProvider
    assert "uncensoredlabs" in AnyLLM.get_supported_providers()
    assert "uncensoredlabs" in AnyLLM.get_registry_provider_names()
    assert LLMProvider("uncensoredlabs") == "uncensoredlabs"
