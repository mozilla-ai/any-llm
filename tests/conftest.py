import logging
import os
from collections import defaultdict
from collections.abc import Generator
from typing import Any

import pytest
from typing_extensions import override

from any_llm.constants import LLMProvider
from tests.constants import CI_EXCLUDED_PROVIDERS, INCLUDE_LOCAL_PROVIDERS, INCLUDE_NON_LOCAL_PROVIDERS, LOCAL_PROVIDERS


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
        LLMProvider.ANTHROPIC: "claude-sonnet-4-6",
        # gemini-2.5-flash is closed to new API keys (404 "no longer available to new users"), so
        # reasoning runs on the same Gemini 3 model the rest of the suite uses. thinking_budget,
        # which is what GoogleProvider sends for reasoning_effort, is still supported on Gemini 3.0
        # for backward compatibility. Google has signalled it goes away for 3.5+, so the provider
        # will need to send thinking_level before this can point at a newer model.
        LLMProvider.GEMINI: "gemini-3-flash-preview",
        # No anthropic model via otari surfaces reasoning content (tested haiku/sonnet/opus, even
        # with reasoning_effort set: OpenAI reasoning_effort is not mapped to Anthropic extended
        # thinking). gpt-oss-120b does emit reasoning, which needs the otari SDK reasoning-string
        # fix (mozilla-ai/otari#145) to deserialize.
        LLMProvider.OTARI: "nebius:openai/gpt-oss-120b",
        LLMProvider.VERTEXAI: "gemini-2.5-flash",
        LLMProvider.GITHUB: "openai/gpt-4.1-nano",
        LLMProvider.GROQ: "openai/gpt-oss-20b",
        # Fireworks removed gpt-oss-120b from serverless on 2026-11-07
        # (https://docs.fireworks.ai/updates/changelog); kimi-k3 returns reasoning_content.
        LLMProvider.FIREWORKS: "accounts/fireworks/models/kimi-k3",
        LLMProvider.OPENAI: "gpt-5-nano",
        # magistral-medium-latest / magistral-small-latest (native reasoning models) are
        # deprecated; mistral-medium-3-5 supports adjustable reasoning via reasoning_effort
        # (high/none only, see MistralProvider._convert_completion_params).
        LLMProvider.MISTRAL: "mistral-medium-3-5",
        LLMProvider.GMI: "zai-org/GLM-5-FP8",
        LLMProvider.XAI: "grok-3-mini-latest",
        LLMProvider.OLLAMA: "qwen3:0.6b",
        LLMProvider.OPENROUTER: "google/gemini-2.5-flash-lite",
        LLMProvider.LLAMAFILE: "N/A",
        LLMProvider.LLAMACPP: "N/A",
        LLMProvider.VLLM: "N/A",
        LLMProvider.CASCADIA: "N/A",
        LLMProvider.ATLASCLOUD: "deepseek-ai/deepseek-v4-flash",
        LLMProvider.KENARI: "deepseek-v4-flash",
        # CI downloads and loads only the LMSTUDIO_MODEL in tests-integration.yaml.
        LLMProvider.LMSTUDIO: "qwen/qwen3-1.7b",
        LLMProvider.AZUREOPENAI: "gpt-4.1-nano",
        LLMProvider.CEREBRAS: "gpt-oss-120b",
        LLMProvider.COHERE: "command-a-reasoning-08-2025",
        # deepseek-reasoner is discontinued 2026-07-24 in favor of the Flash model, where
        # thinking mode is now a request-level toggle (see DeepseekProvider._convert_completion_params)
        # rather than a dedicated model name. deepseek-v4-flash is a legacy alias of deepseek-flash.
        LLMProvider.DEEPSEEK: "deepseek-flash",
        # kimi-k2-thinking and kimi-thinking-preview are discontinued; kimi-k2.6 is the
        # current reasoning-capable model (thinking mode, native multimodal).
        LLMProvider.MOONSHOT: "kimi-k2.6",
        LLMProvider.BEDROCK: "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        LLMProvider.HUGGINGFACE: "Qwen/Qwen2.5-72B-Instruct",
        LLMProvider.NEOSANTARA: "deepseek-v4-flash",
        LLMProvider.NEBIUS: "openai/gpt-oss-120b",
        LLMProvider.SAMBANOVA: "gpt-oss-120b",
        # Together removed gpt-oss-20b from serverless on 2026-09-15 (400 "Unable to access
        # non-serverless model"); the 120b sibling stays serverless and reports reasoning in the
        # `reasoning` field TogetherProvider reads, including while streaming.
        LLMProvider.TOGETHER: "openai/gpt-oss-120b",
        # Nebius removed Qwen3.5-397B-A17B on 2026-11-09
        # (https://docs.tokenfactory.nebius.com/november-2026-deprecation-notice).
        LLMProvider.PORTKEY: "@nebius-any-llm/openai/gpt-oss-120b",
        LLMProvider.MINIMAX: "MiniMax-M3.1-Flash",
        # glm-5.3-flash allows 50 concurrent requests on the CI account (glm-4.5-flash allows 2).
        LLMProvider.ZAI: "glm-5.3-flash",
        LLMProvider.DEEPINFRA: "deepseek-ai/DeepSeek-R1",
        LLMProvider.TELNYX: "moonshotai/Kimi-K2.6",
        # Always reasons, so reasoning content comes back whatever effort is asked for.
        LLMProvider.VERDA: "glm-5-4",
    }


# Use small models for testing to make sure they work
@pytest.fixture
def provider_model_map() -> dict[LLMProvider, str]:
    return {
        LLMProvider.MISTRAL: "mistral-small-latest",
        LLMProvider.ANTHROPIC: "claude-haiku-4-5",
        # deepseek-chat is discontinued 2026-07-24 in favor of the Flash model; thinking mode
        # defaults to disabled for it unless reasoning_effort is set (see
        # DeepseekProvider._convert_completion_params), matching the old deepseek-chat behavior.
        # deepseek-v4-flash is a legacy alias of deepseek-flash.
        LLMProvider.DEEPSEEK: "deepseek-flash",
        LLMProvider.OPENAI: "gpt-5-nano",
        # otari routes provider:model; anthropic is the only upstream the test account serves reliably.
        LLMProvider.OTARI: "anthropic:claude-haiku-4-5",
        LLMProvider.GEMINI: "gemini-3-flash-preview",
        LLMProvider.GMI: "zai-org/GLM-5-FP8",
        LLMProvider.GITHUB: "openai/gpt-4.1-nano",
        LLMProvider.VERTEXAI: "gemini-3-flash-preview",
        LLMProvider.MOONSHOT: "kimi-k3",
        LLMProvider.SAMBANOVA: "gpt-oss-120b",
        LLMProvider.TOGETHER: "Qwen/Qwen3.5-9B",
        LLMProvider.XAI: "grok-3-mini-latest",
        LLMProvider.INCEPTION: "mercury",
        LLMProvider.NEOSANTARA: "gemini-3-flash-preview",
        LLMProvider.NEBIUS: "openai/gpt-oss-120b",
        LLMProvider.OLLAMA: "llama3.2:1b",
        LLMProvider.LLAMAFILE: "N/A",
        LLMProvider.LMSTUDIO: "qwen/qwen3-1.7b",  # small model keeps the LM Studio cache under the 10GB Actions limit; you must have LM Studio running and the server enabled
        LLMProvider.VLLM: "Qwen/Qwen2.5-0.5B-Instruct",
        LLMProvider.CASCADIA: "Qwen/Qwen2.5-0.5B-Instruct",
        LLMProvider.ATLASCLOUD: "deepseek-v3",
        LLMProvider.KENARI: "deepseek-v4-flash",
        LLMProvider.COHERE: "command-a-03-2025",
        LLMProvider.CEREBRAS: "gpt-oss-120b",
        LLMProvider.HUGGINGFACE: "Qwen/Qwen2.5-72B-Instruct",
        LLMProvider.BEDROCK: "amazon.nova-lite-v1:0",
        LLMProvider.SAGEMAKER: "<sagemaker_endpoint_name>",
        LLMProvider.WATSONX: "ibm/granite-3-8b-instruct",
        # Fireworks removed gpt-oss-120b from serverless on 2026-11-07
        # (https://docs.fireworks.ai/updates/changelog).
        LLMProvider.FIREWORKS: "accounts/fireworks/models/kimi-k3",
        LLMProvider.GROQ: "openai/gpt-oss-20b",
        LLMProvider.PORTKEY: "@any-llm-test/gpt-4.1-mini",
        LLMProvider.LLAMA: "Llama-4-Maverick-17B-128E-Instruct-FP8",
        LLMProvider.AZURE: "openai/gpt-4.1-nano",
        LLMProvider.AZUREOPENAI: "gpt-4.1-nano",
        LLMProvider.PERPLEXITY: "sonar",
        LLMProvider.OPENROUTER: "google/gemini-2.5-flash-lite",
        LLMProvider.LLAMACPP: "N/A",
        LLMProvider.MINIMAX: "MiniMax-M3.1-Flash",
        LLMProvider.ZAI: "glm-4-32b-0414-128k",
        LLMProvider.DEEPINFRA: "meta-llama/Meta-Llama-3.1-8B-Instruct",
        LLMProvider.EDENAI: "openai/gpt-4o-mini",
        LLMProvider.TELNYX: "meta-llama/Meta-Llama-3.1-8B-Instruct",
        LLMProvider.VERDA: "deepseek-4-1-flash-1017",
    }


@pytest.fixture
def provider_image_model_map(provider_model_map: dict[LLMProvider, str]) -> dict[LLMProvider, str]:
    return {
        **provider_model_map,
        LLMProvider.OPENAI: "gpt-5-mini",  # Slightly more powerful so that it doesn't get caught in a loop of logic
        LLMProvider.WATSONX: "meta-llama/llama-guard-3-11b-vision",
        LLMProvider.SAMBANOVA: "gemma-4-31B-it",
        LLMProvider.NEBIUS: "google/gemma-3-27b-it",
        LLMProvider.OPENROUTER: "google/gemini-2.5-flash-lite",
        LLMProvider.COHERE: "command-a-vision-07-2025",  # command-a-03-2025 rejects image content
        LLMProvider.MINIMAX: "MiniMax-M4",
        LLMProvider.OLLAMA: "llava-phi3",  # Fast vision model compatible with OpenAI format
        LLMProvider.FIREWORKS: "accounts/fireworks/models/kimi-k3",
        LLMProvider.BEDROCK: "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        LLMProvider.NEOSANTARA: "gemini-3-flash-preview",  # Vision model compatible with OpenAI format
    }


# Embedding model map - only for providers that support embeddings
@pytest.fixture
def embedding_provider_model_map() -> dict[LLMProvider, str]:
    return {
        LLMProvider.OPENAI: "text-embedding-ada-002",
        LLMProvider.NEOSANTARA: "text-embedding-3-small",
        LLMProvider.NEBIUS: "Qwen/Qwen3-Embedding-8B",
        LLMProvider.SAMBANOVA: "Meta-Llama-3.1-8B-Instruct",
        LLMProvider.MISTRAL: "mistral-embed",
        LLMProvider.BEDROCK: "amazon.titan-embed-text-v2:0",
        LLMProvider.COHERE: "embed-v4.0",
        LLMProvider.SAGEMAKER: "<sagemaker_endpoint_name>",
        LLMProvider.OLLAMA: "gpt-oss:20b",
        LLMProvider.LLAMAFILE: "N/A",
        LLMProvider.LMSTUDIO: "text-embedding-nomic-embed-text-v1.5",
        LLMProvider.GEMINI: "gemini-embedding-001",
        LLMProvider.GITHUB: "openai/text-embedding-3-small",
        LLMProvider.VERTEXAI: "gemini-embedding-001",
        LLMProvider.AZURE: "openai/text-embedding-3-small",
        LLMProvider.VOYAGE: "voyage-3.5-lite",
        LLMProvider.LLAMACPP: "N/A",
        # otari intentionally omitted: the test account has no embedding model (see otari-ai #1036),
        # so test_embedding skips otari.
        LLMProvider.AZUREOPENAI: "gpt-4.1-nano",  # Not an embedding model but it's the only one we have deployed in Azure OpenAI
        LLMProvider.OPENROUTER: "qwen/qwen3-embedding-8b",
        LLMProvider.DEEPINFRA: "BAAI/bge-base-en-v1.5",
        LLMProvider.TOGETHER: "intfloat/multilingual-e5-large-instruct",
        LLMProvider.EDENAI: "openai/text-embedding-3-small",
    }


@pytest.fixture
def rerank_provider_model_map() -> dict[LLMProvider, str]:
    return {
        LLMProvider.COHERE: "rerank-v3.5",
        LLMProvider.FIREWORKS: "accounts/fireworks/models/qwen3-reranker-8b",
        LLMProvider.OPENROUTER: "qwen/qwen3-reranker-8b",
        # rerank-3/rerank-3-lite are still in preview; 2.5-lite is the current GA latency model.
        LLMProvider.VOYAGE: "rerank-2.5-lite",
        # together intentionally omitted: Together serves no rerank model on its serverless tier
        # (https://docs.together.ai/docs/serverless-models), so there is no model a plain
        # TOGETHER_API_KEY can reach. See RERANK_INFRA_NOT_CONFIGURED_IN_CI in
        # tests/integration/test_rerank.py.
        # otari intentionally omitted: the test account routes only Anthropic upstreams, which
        # have no rerank endpoint, so test_rerank skips otari.
    }


@pytest.fixture
def decide_provider_model_map() -> dict[LLMProvider, str]:
    return {
        # llama-server ignores the model when it serves one model.
        LLMProvider.LLAMACPP: "N/A",
        LLMProvider.OPENROUTER: "typesafe/jev-1.13",
        LLMProvider.TYPESAFE: "jev-latest",
    }


@pytest.fixture
def video_provider_model_map() -> dict[LLMProvider, str]:
    return {
        LLMProvider.DEEPINFRA: "ByteDance/Seedance-2.0",
        LLMProvider.GEMINI: "gemini-omni-1.1-flash",
        LLMProvider.TOGETHER: "ByteDance/Seedance-2.0",
    }


@pytest.fixture
def provider_client_config() -> dict[LLMProvider, dict[str, Any]]:
    return {
        LLMProvider.ANTHROPIC: {"timeout": 10},
        LLMProvider.AZURE: {
            "api_base": "https://models.github.ai/inference",
        },
        LLMProvider.BEDROCK: {"region_name": "us-east-1"},
        LLMProvider.CEREBRAS: {"timeout": 10},
        LLMProvider.COHERE: {"timeout": 10},
        # otari omits a default api_base: the provider resolves the hosted endpoint from
        # OTARI_AI_TOKEN (platform mode), and is skipped when unconfigured (see
        # tests/integration/conftest.py).
        LLMProvider.GROQ: {"timeout": 10},
        LLMProvider.LLAMACPP: {"api_base": "http://127.0.0.1:8090/v1"},
        LLMProvider.VLLM: {"api_base": "http://127.0.0.1:8080/v1"},
        LLMProvider.CASCADIA: {"api_base": "http://localhost:9090/v1"},
        LLMProvider.MISTRAL: {"timeout_ms": 100000},
        LLMProvider.NEOSANTARA: {"timeout": 10},
        LLMProvider.NEBIUS: {"api_base": "https://api.studio.nebius.com/v1/"},
        LLMProvider.OPENAI: {"timeout": 10},
        LLMProvider.TOGETHER: {"timeout": 10},
        LLMProvider.VOYAGE: {"timeout": 10},
        LLMProvider.WATSONX: {
            "api_base": "https://us-south.ml.cloud.ibm.com",
            "project_id": "5b083ace-95a6-4f95-a0a0-d4c5d9e98ca0",
        },
        LLMProvider.XAI: {"timeout": 100},
        LLMProvider.AZUREOPENAI: {
            "api_base": "https://mlrun-me8bof5t-eastus2.cognitiveservices.azure.com/",
            "api_version": "v1",
        },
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
