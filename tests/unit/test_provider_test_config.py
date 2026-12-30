from typing import Any

import pytest

from any_llm.constants import LLMProvider
from tests import conftest as shared_fixtures
from tests.provider_config import PROVIDER_TEST_CONFIGS, ProviderTestConfig


@pytest.fixture
def test_provider_configs(monkeypatch: pytest.MonkeyPatch) -> dict[LLMProvider, ProviderTestConfig]:
    configs = {
        LLMProvider.OPENAI: ProviderTestConfig(
            completion_model="completion-model",
            reasoning_model="reasoning-model",
            client_config={"timeout": 10, "default_headers": {"X-Test": "original"}},
        ),
        LLMProvider.COHERE: ProviderTestConfig(
            completion_model="text-model",
            image_model="vision-model",
            rerank_model="rerank-model",
        ),
        LLMProvider.VOYAGE: ProviderTestConfig(embedding_model="embedding-model"),
        LLMProvider.TYPESAFE: ProviderTestConfig(decide_model="decision-model"),
        LLMProvider.GEMINI: ProviderTestConfig(video_model="video-model"),
        LLMProvider.OTARI: ProviderTestConfig(),
    }
    monkeypatch.setattr(shared_fixtures, "PROVIDER_TEST_CONFIGS", configs)
    return configs


@pytest.mark.usefixtures("test_provider_configs")
@pytest.mark.parametrize(
    ("fixture_name", "expected"),
    [
        (
            "provider_model_map",
            {LLMProvider.OPENAI: "completion-model", LLMProvider.COHERE: "text-model"},
        ),
        ("provider_reasoning_model_map", {LLMProvider.OPENAI: "reasoning-model"}),
        (
            "provider_image_model_map",
            {LLMProvider.OPENAI: "completion-model", LLMProvider.COHERE: "vision-model"},
        ),
        ("embedding_provider_model_map", {LLMProvider.VOYAGE: "embedding-model"}),
        ("rerank_provider_model_map", {LLMProvider.COHERE: "rerank-model"}),
        ("decide_provider_model_map", {LLMProvider.TYPESAFE: "decision-model"}),
        ("video_provider_model_map", {LLMProvider.GEMINI: "video-model"}),
        (
            "provider_client_config",
            {LLMProvider.OPENAI: {"timeout": 10, "default_headers": {"X-Test": "original"}}},
        ),
    ],
)
def test_provider_fixture_maps(
    request: pytest.FixtureRequest, fixture_name: str, expected: dict[LLMProvider, Any]
) -> None:
    assert request.getfixturevalue(fixture_name) == expected


def test_provider_client_config_is_not_shared(
    test_provider_configs: dict[LLMProvider, ProviderTestConfig],
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    provider_client_config[LLMProvider.OPENAI]["timeout"] = 20
    provider_client_config[LLMProvider.OPENAI]["default_headers"]["X-Test"] = "changed"
    assert test_provider_configs[LLMProvider.OPENAI].client_config == {
        "timeout": 10,
        "default_headers": {"X-Test": "original"},
    }


def test_azure_provider_test_config_has_no_client_config() -> None:
    assert PROVIDER_TEST_CONFIGS[LLMProvider.AZURE].client_config is None
