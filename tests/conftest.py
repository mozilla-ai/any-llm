import logging
import os
from collections import defaultdict
from collections.abc import Generator
from copy import deepcopy
from typing import Any

import pytest
from typing_extensions import override

from any_llm.constants import LLMProvider
from tests.constants import CI_EXCLUDED_PROVIDERS, INCLUDE_LOCAL_PROVIDERS, INCLUDE_NON_LOCAL_PROVIDERS, LOCAL_PROVIDERS
from tests.provider_config import PROVIDER_TEST_CONFIGS


class _IgnoreEventLoopClosedFilter(logging.Filter):
    """Drop the noisy ``Event loop is closed`` records asyncio logs during teardown.

    pytest-asyncio uses a function-scoped event loop, so the loop is closed at the end of
    each async test. httpx ``AsyncClient`` instances held by providers are finalized
    afterwards and schedule ``aclose()`` on the already-closed loop, which asyncio reports
    through its logger as ``RuntimeError: Event loop is closed``. These are teardown
    artifacts, not real failures; every other asyncio record passes through untouched.
    """

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        return "Event loop is closed" not in record.getMessage()


def pytest_configure(config: pytest.Config) -> None:
    logging.getLogger("asyncio").addFilter(_IgnoreEventLoopClosedFilter())


@pytest.fixture
def provider_reasoning_model_map() -> dict[LLMProvider, str]:
    return {
        provider: config.reasoning_model
        for provider, config in PROVIDER_TEST_CONFIGS.items()
        if config.reasoning_model is not None
    }


# Use small models for testing to make sure they work
@pytest.fixture
def provider_model_map() -> dict[LLMProvider, str]:
    return {
        provider: config.completion_model
        for provider, config in PROVIDER_TEST_CONFIGS.items()
        if config.completion_model is not None
    }


@pytest.fixture
def provider_image_model_map(provider_model_map: dict[LLMProvider, str]) -> dict[LLMProvider, str]:
    return {
        **provider_model_map,
        **{
            provider: config.image_model
            for provider, config in PROVIDER_TEST_CONFIGS.items()
            if config.image_model is not None
        },
    }


# Embedding model map - only for providers that support embeddings
@pytest.fixture
def embedding_provider_model_map() -> dict[LLMProvider, str]:
    return {
        provider: config.embedding_model
        for provider, config in PROVIDER_TEST_CONFIGS.items()
        if config.embedding_model is not None
    }


@pytest.fixture
def rerank_provider_model_map() -> dict[LLMProvider, str]:
    return {
        provider: config.rerank_model
        for provider, config in PROVIDER_TEST_CONFIGS.items()
        if config.rerank_model is not None
    }


@pytest.fixture
def decide_provider_model_map() -> dict[LLMProvider, str]:
    return {
        provider: config.decide_model
        for provider, config in PROVIDER_TEST_CONFIGS.items()
        if config.decide_model is not None
    }


@pytest.fixture
def video_provider_model_map() -> dict[LLMProvider, str]:
    return {
        provider: config.video_model
        for provider, config in PROVIDER_TEST_CONFIGS.items()
        if config.video_model is not None
    }


@pytest.fixture
def provider_client_config() -> dict[LLMProvider, dict[str, Any]]:
    return {
        provider: deepcopy(config.client_config)
        for provider, config in PROVIDER_TEST_CONFIGS.items()
        if config.client_config is not None
    }


def _get_providers_for_testing() -> list[LLMProvider]:
    """Get the list of providers to test based on INCLUDE_LOCAL_PROVIDERS and INCLUDE_NON_LOCAL_PROVIDERS settings."""
    all_providers = list(LLMProvider)

    filtered = []
    if INCLUDE_LOCAL_PROVIDERS:
        filtered.extend([provider for provider in all_providers if provider in LOCAL_PROVIDERS])
    if INCLUDE_NON_LOCAL_PROVIDERS:
        filtered.extend([provider for provider in all_providers if provider not in LOCAL_PROVIDERS])

    return [provider for provider in filtered if provider not in CI_EXCLUDED_PROVIDERS]


@pytest.fixture(params=_get_providers_for_testing(), ids=lambda x: x.value)
def provider(request: pytest.FixtureRequest) -> LLMProvider:
    return request.param  # type: ignore[no-any-return]


@pytest.fixture
def tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current temperature for a given location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City and country e.g. Paris, France"}
                    },
                    "required": ["location"],
                },
            },
        }
    ]


@pytest.fixture
def agent_loop_messages() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "What is the weather like in Salvaterra?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "foo", "function": {"name": "get_weather", "arguments": '{"location": "Salvaterra"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "foo", "content": "sunny"},
    ]


# =============================================================================
# Retry Statistics Tracking (for pytest-rerunfailures integration)
# =============================================================================

_retry_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"attempts": 1, "final_outcome": "passed"})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Generator[None, Any, None]:
    """Track retry attempts for each test using pytest-rerunfailures execution_count."""
    outcome = yield
    rep = outcome.get_result()

    if rep.when == "call":
        test_name = item.nodeid
        execution_count = getattr(item, "execution_count", 1)

        _retry_stats[test_name]["attempts"] = execution_count
        _retry_stats[test_name]["final_outcome"] = rep.outcome


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    """Add retry summary to terminal output."""
    retried_tests = {k: v for k, v in _retry_stats.items() if v["attempts"] > 1}

    if not retried_tests:
        return

    terminalreporter.write_sep("=", "RETRY SUMMARY")
    terminalreporter.write_line(f"Tests that required retries: {len(retried_tests)}")
    terminalreporter.write_line("")

    for test_name, stats in sorted(retried_tests.items()):
        terminalreporter.write_line(f"  {test_name}: {stats['attempts']} attempts, final: {stats['final_outcome']}")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write retry summary to GitHub Actions job summary (GITHUB_STEP_SUMMARY)."""
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_file:
        return

    retried_tests = {k: v for k, v in _retry_stats.items() if v["attempts"] > 1}

    if not retried_tests:
        return

    with open(summary_file, "a") as f:
        f.write("\n## 🔄 Test Retry Summary\n\n")
        f.write(f"**{len(retried_tests)} test(s) required retries**\n\n")
        f.write("| Test | Attempts | Final Result |\n")
        f.write("|------|----------|-------------|\n")

        for test_name, stats in sorted(retried_tests.items()):
            short_name = test_name.split("::")[-1] if "::" in test_name else test_name
            result_emoji = "✅" if stats["final_outcome"] == "passed" else "❌"
            f.write(f"| `{short_name}` | {stats['attempts']} | {result_emoji} {stats['final_outcome']} |\n")
