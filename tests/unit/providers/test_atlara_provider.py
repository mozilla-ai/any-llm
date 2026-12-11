import pytest

from any_llm.any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.providers.registry import get_registry_config, get_registry_provider_class

AtlaraProvider = get_registry_provider_class("atlara")


def test_provider_metadata() -> None:
    provider = AtlaraProvider(api_key="test-api-key")
    assert provider.PROVIDER_NAME == "atlara"
    assert provider.API_BASE == "https://api.atlara.ai/v1"
    assert provider.ENV_API_KEY_NAME == "ATLARA_API_KEY"
    assert provider.ENV_API_BASE_NAME == "ATLARA_API_BASE"
    assert provider.PROVIDER_DOCUMENTATION_URL == "https://cloud.atlara.ai/docs"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # Atlara is a hosted, keyed API: constructing without a key must fail.
    monkeypatch.delenv("ATLARA_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError):
        AtlaraProvider()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLARA_API_KEY", "env-key")
    provider = AtlaraProvider()
    assert provider._verify_and_set_api_key(None) == "env-key"


def test_explicit_api_key_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLARA_API_KEY", "env-key")
    provider = AtlaraProvider(api_key="explicit-key")
    assert provider._verify_and_set_api_key("explicit-key") == "explicit-key"


def test_api_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLARA_API_BASE", "https://proxy.internal/v1")
    provider = AtlaraProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) == "https://proxy.internal/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://proxy.internal/v1"


def test_api_base_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATLARA_API_BASE", raising=False)
    provider = AtlaraProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) is None
    assert str(provider.client.base_url).rstrip("/") == "https://api.atlara.ai/v1"


def test_explicit_api_base_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLARA_API_BASE", "https://proxy.internal/v1")
    provider = AtlaraProvider(api_key="test-api-key", api_base="https://explicit.example/v1")
    assert provider._resolve_api_base("https://explicit.example/v1") == "https://explicit.example/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://explicit.example/v1"


def test_capability_flags() -> None:
    assert AtlaraProvider.SUPPORTS_COMPLETION
    assert AtlaraProvider.SUPPORTS_COMPLETION_STREAMING
    assert AtlaraProvider.SUPPORTS_LIST_MODELS
    assert not AtlaraProvider.SUPPORTS_COMPLETION_REASONING
    assert not AtlaraProvider.SUPPORTS_COMPLETION_IMAGE
    assert not AtlaraProvider.SUPPORTS_COMPLETION_PDF
    assert not AtlaraProvider.SUPPORTS_EMBEDDING
    assert not AtlaraProvider.SUPPORTS_MODERATION
    assert not AtlaraProvider.SUPPORTS_BATCH
    assert not AtlaraProvider.SUPPORTS_IMAGE_GENERATION
    assert not AtlaraProvider.SUPPORTS_RERANK
    assert not AtlaraProvider.SUPPORTS_RESPONSES


def test_registered_in_registry_and_loader() -> None:
    assert get_registry_config("atlara") is not None
    assert AnyLLM.get_provider_class("atlara") is AtlaraProvider
    assert "atlara" in AnyLLM.get_supported_providers()
    assert "atlara" in AnyLLM.get_registry_provider_names()
    assert LLMProvider("atlara") == "atlara"
