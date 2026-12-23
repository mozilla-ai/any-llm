import pytest

from any_llm.any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.providers.registry import get_registry_config, get_registry_provider_class

CometapiProvider = get_registry_provider_class("cometapi")


def test_provider_metadata() -> None:
    provider = CometapiProvider(api_key="test-api-key")
    assert provider.PROVIDER_NAME == "cometapi"
    assert provider.API_BASE == "https://api.cometapi.com/v1"
    assert provider.ENV_API_KEY_NAME == "COMETAPI_API_KEY"
    assert provider.ENV_API_BASE_NAME == "COMETAPI_API_BASE"
    assert provider.PROVIDER_DOCUMENTATION_URL == "https://www.cometapi.com/quickstart/"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # CometAPI is a hosted, keyed API: constructing without a key must fail.
    monkeypatch.delenv("COMETAPI_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError):
        CometapiProvider()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMETAPI_API_KEY", "env-key")
    provider = CometapiProvider()
    assert provider._verify_and_set_api_key(None) == "env-key"


def test_explicit_api_key_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMETAPI_API_KEY", "env-key")
    provider = CometapiProvider(api_key="explicit-key")
    assert provider._verify_and_set_api_key("explicit-key") == "explicit-key"


def test_api_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMETAPI_API_BASE", "https://proxy.internal/v1")
    provider = CometapiProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) == "https://proxy.internal/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://proxy.internal/v1"


def test_api_base_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COMETAPI_API_BASE", raising=False)
    provider = CometapiProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) is None
    assert str(provider.client.base_url).rstrip("/") == "https://api.cometapi.com/v1"


def test_explicit_api_base_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMETAPI_API_BASE", "https://proxy.internal/v1")
    provider = CometapiProvider(api_key="test-api-key", api_base="https://explicit.example/v1")
    assert provider._resolve_api_base("https://explicit.example/v1") == "https://explicit.example/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://explicit.example/v1"


def test_capability_flags() -> None:
    assert CometapiProvider.SUPPORTS_COMPLETION
    assert CometapiProvider.SUPPORTS_COMPLETION_STREAMING
    assert CometapiProvider.SUPPORTS_LIST_MODELS
    assert not CometapiProvider.SUPPORTS_COMPLETION_N
    assert not CometapiProvider.SUPPORTS_COMPLETION_REASONING
    assert not CometapiProvider.SUPPORTS_COMPLETION_IMAGE
    assert not CometapiProvider.SUPPORTS_COMPLETION_PDF
    assert not CometapiProvider.SUPPORTS_EMBEDDING
    assert not CometapiProvider.SUPPORTS_MODERATION
    assert not CometapiProvider.SUPPORTS_BATCH
    assert not CometapiProvider.SUPPORTS_IMAGE_GENERATION
    assert not CometapiProvider.SUPPORTS_RERANK
    assert not CometapiProvider.SUPPORTS_RESPONSES


def test_registered_in_registry_and_loader() -> None:
    assert get_registry_config("cometapi") is not None
    assert AnyLLM.get_provider_class("cometapi") is CometapiProvider
    assert "cometapi" in AnyLLM.get_supported_providers()
    assert "cometapi" in AnyLLM.get_registry_provider_names()
    assert LLMProvider("cometapi") == "cometapi"
