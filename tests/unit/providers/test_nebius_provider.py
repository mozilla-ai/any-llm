import pytest

from any_llm import AnyLLM
from any_llm.providers.nebius import NebiusProvider


def test_nebius_supports_responses() -> None:
    provider = AnyLLM.create("nebius", api_key="dummy_key")
    assert provider.SUPPORTS_RESPONSES is True


def test_nebius_defaults_to_token_factory_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEBIUS_API_BASE", raising=False)
    provider = NebiusProvider(api_key="dummy_key")
    assert str(provider.client.base_url).rstrip("/") == "https://api.tokenfactory.nebius.com/v1"


def test_nebius_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_BASE", "https://proxy.internal/v1")
    provider = NebiusProvider(api_key="dummy_key")
    assert str(provider.client.base_url).rstrip("/") == "https://proxy.internal/v1"
