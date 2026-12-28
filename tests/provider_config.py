from dataclasses import dataclass
from typing import Any

from any_llm.constants import LLMProvider


@dataclass(frozen=True, kw_only=True)
class ProviderTestConfig:
    """CI model choices, independent of a provider's runtime capabilities."""

    completion_model: str | None = None
    reasoning_model: str | None = None
    image_model: str | None = None
    embedding_model: str | None = None
    rerank_model: str | None = None
    decide_model: str | None = None
    video_model: str | None = None
    client_config: dict[str, Any] | None = None


# A missing model leaves that provider out of the corresponding fixture map.
# Image tests retain the completion model unless an image-specific model is set.
PROVIDER_TEST_CONFIGS: dict[LLMProvider, ProviderTestConfig] = {
    LLMProvider.ANTHROPIC: ProviderTestConfig(
        completion_model="claude-haiku-4-5",
        reasoning_model="claude-sonnet-4-6",
        client_config={"timeout": 10},
    ),
    LLMProvider.ATLASCLOUD: ProviderTestConfig(
        completion_model="deepseek-v3",
        reasoning_model="deepseek-ai/deepseek-v4-flash",
    ),
    LLMProvider.AZURE: ProviderTestConfig(
        completion_model="openai/gpt-4.1-nano",
        embedding_model="openai/text-embedding-3-small",
        client_config={
            "api_base": "https://models.github.ai/inference",
        },
    ),
    LLMProvider.AZUREOPENAI: ProviderTestConfig(
        completion_model="gpt-4.1-nano",
        reasoning_model="gpt-4.1-nano",
        # Not an embedding model but it's the only one we have deployed in Azure OpenAI
        embedding_model="gpt-4.1-nano",
        client_config={
            "api_base": "https://mlrun-me8bof5t-eastus2.cognitiveservices.azure.com/",
            "api_version": "v1",
        },
    ),
    LLMProvider.BEDROCK: ProviderTestConfig(
        completion_model="amazon.nova-lite-v1:0",
        reasoning_model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        image_model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        embedding_model="amazon.titan-embed-text-v2:0",
        client_config={"region_name": "us-east-1"},
    ),
    LLMProvider.CASCADIA: ProviderTestConfig(
        completion_model="Qwen/Qwen2.5-0.5B-Instruct",
        reasoning_model="N/A",
        client_config={"api_base": "http://localhost:9090/v1"},
    ),
    LLMProvider.CEREBRAS: ProviderTestConfig(
        completion_model="gpt-oss-120b",
        reasoning_model="gpt-oss-120b",
        client_config={"timeout": 10},
    ),
    LLMProvider.COHERE: ProviderTestConfig(
        completion_model="command-a-03-2025",
        reasoning_model="command-a-reasoning-08-2025",
        # command-a-03-2025 rejects image content
        image_model="command-a-vision-07-2025",
        embedding_model="embed-v4.0",
        rerank_model="rerank-v3.5",
        client_config={"timeout": 10},
    ),
    LLMProvider.DEEPINFRA: ProviderTestConfig(
        completion_model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        reasoning_model="deepseek-ai/DeepSeek-R1",
        embedding_model="BAAI/bge-base-en-v1.5",
        video_model="ByteDance/Seedance-2.0",
    ),
    LLMProvider.DEEPSEEK: ProviderTestConfig(
        # deepseek-chat is discontinued 2026-07-24 in favor of the Flash model; thinking mode
        # defaults to disabled for it unless reasoning_effort is set (see
        # DeepseekProvider._convert_completion_params), matching the old deepseek-chat behavior.
        # deepseek-v4-flash is a legacy alias of deepseek-flash.
        completion_model="deepseek-flash",
        # deepseek-reasoner is discontinued 2026-07-24 in favor of the Flash model, where
        # thinking mode is now a request-level toggle (see DeepseekProvider._convert_completion_params)
        # rather than a dedicated model name. deepseek-v4-flash is a legacy alias of deepseek-flash.
        reasoning_model="deepseek-flash",
    ),
    LLMProvider.EDENAI: ProviderTestConfig(
        completion_model="openai/gpt-4o-mini",
        embedding_model="openai/text-embedding-3-small",
    ),
    LLMProvider.FIREWORKS: ProviderTestConfig(
        # Fireworks removed gpt-oss-120b from serverless on 2026-11-07
        # (https://docs.fireworks.ai/updates/changelog); kimi-k3 returns reasoning_content.
        completion_model="accounts/fireworks/models/kimi-k3",
        reasoning_model="accounts/fireworks/models/kimi-k3",
        image_model="accounts/fireworks/models/kimi-k3",
        rerank_model="accounts/fireworks/models/qwen3-reranker-8b",
    ),
    LLMProvider.GEMINI: ProviderTestConfig(
        completion_model="gemini-3-flash-preview",
        # gemini-2.5-flash is closed to new API keys (404 "no longer available to new users"), so
        # reasoning runs on the same Gemini 3 model the rest of the suite uses. thinking_budget,
        # which is what GoogleProvider sends for reasoning_effort, is still supported on Gemini 3.0
        # for backward compatibility. Google has signalled it goes away for 3.5+, so the provider
        # will need to send thinking_level before this can point at a newer model.
        reasoning_model="gemini-3-flash-preview",
        embedding_model="gemini-embedding-001",
        video_model="gemini-omni-1.1-flash",
    ),
    LLMProvider.GITHUB: ProviderTestConfig(
        completion_model="openai/gpt-4.1-nano",
        reasoning_model="openai/gpt-4.1-nano",
        embedding_model="openai/text-embedding-3-small",
    ),
    LLMProvider.GMI: ProviderTestConfig(
        completion_model="zai-org/GLM-5-FP8",
        reasoning_model="zai-org/GLM-5-FP8",
    ),
    LLMProvider.GROQ: ProviderTestConfig(
        completion_model="openai/gpt-oss-20b",
        reasoning_model="openai/gpt-oss-20b",
        client_config={"timeout": 10},
    ),
    LLMProvider.HUGGINGFACE: ProviderTestConfig(
        completion_model="Qwen/Qwen2.5-72B-Instruct",
        reasoning_model="Qwen/Qwen2.5-72B-Instruct",
    ),
    LLMProvider.INCEPTION: ProviderTestConfig(
        completion_model="mercury",
    ),
    LLMProvider.KENARI: ProviderTestConfig(
        completion_model="deepseek-v4-flash",
        reasoning_model="deepseek-v4-flash",
    ),
    LLMProvider.LLAMA: ProviderTestConfig(
        completion_model="Llama-4-Maverick-17B-128E-Instruct-FP8",
    ),
    LLMProvider.LLAMACPP: ProviderTestConfig(
        completion_model="N/A",
        reasoning_model="N/A",
        embedding_model="N/A",
        # llama-server ignores the model when it serves one model.
        decide_model="N/A",
        client_config={"api_base": "http://127.0.0.1:8090/v1"},
    ),
    LLMProvider.LLAMAFILE: ProviderTestConfig(
        completion_model="N/A",
        reasoning_model="N/A",
        embedding_model="N/A",
    ),
    LLMProvider.LMSTUDIO: ProviderTestConfig(
        # small model keeps the LM Studio cache under the 10GB Actions limit; you must have LM Studio running and the server enabled
        completion_model="qwen/qwen3-1.7b",
        # CI downloads and loads only the LMSTUDIO_MODEL in tests-integration.yaml.
        reasoning_model="qwen/qwen3-1.7b",
        embedding_model="text-embedding-nomic-embed-text-v1.5",
    ),
    LLMProvider.MINIMAX: ProviderTestConfig(
        completion_model="MiniMax-M3.1-Flash",
        reasoning_model="MiniMax-M3.1-Flash",
        image_model="MiniMax-M4",
    ),
    LLMProvider.MISTRAL: ProviderTestConfig(
        completion_model="mistral-small-latest",
        # magistral-medium-latest / magistral-small-latest (native reasoning models) are
        # deprecated; mistral-medium-3-5 supports adjustable reasoning via reasoning_effort
        # (high/none only, see MistralProvider._convert_completion_params).
        reasoning_model="mistral-medium-3-5",
        embedding_model="mistral-embed",
        client_config={"timeout_ms": 100000},
    ),
    LLMProvider.MOONSHOT: ProviderTestConfig(
        completion_model="kimi-k3",
        # kimi-k2-thinking and kimi-thinking-preview are discontinued; kimi-k2.6 is the
        # current reasoning-capable model (thinking mode, native multimodal).
        reasoning_model="kimi-k2.6",
    ),
    LLMProvider.NEBIUS: ProviderTestConfig(
        completion_model="openai/gpt-oss-120b",
        reasoning_model="openai/gpt-oss-120b",
        # Nebius removed gemma-3-27b-it on 2026-12-21
        # (https://docs.tokenfactory.nebius.com/model-deprecations-december-2026).
        image_model="Qwen/Qwen3.8-27B",
        embedding_model="Qwen/Qwen3-Embedding-8B",
    ),
    LLMProvider.NEOSANTARA: ProviderTestConfig(
        completion_model="gemini-3-flash-preview",
        reasoning_model="deepseek-v4-flash",
        # Vision model compatible with OpenAI format
        image_model="gemini-3-flash-preview",
        embedding_model="text-embedding-3-small",
        client_config={"timeout": 10},
    ),
    LLMProvider.OLLAMA: ProviderTestConfig(
        completion_model="llama3.2:1b",
        reasoning_model="qwen3:0.6b",
        # Fast vision model compatible with OpenAI format
        image_model="llava-phi3",
        embedding_model="gpt-oss:20b",
    ),
    LLMProvider.OPENAI: ProviderTestConfig(
        # Mini supports Chat Completions tools without overriding the default reasoning effort.
        completion_model="gpt-5.4-mini",
        # Luna reasons by default; Mini requires an explicit effort to enable reasoning.
        reasoning_model="gpt-6-luna",
        image_model="gpt-5.4-mini",
        embedding_model="text-embedding-ada-002",
        client_config={"timeout": 10},
    ),
    LLMProvider.OPENROUTER: ProviderTestConfig(
        completion_model="google/gemini-2.5-flash-lite",
        reasoning_model="google/gemini-2.5-flash-lite",
        image_model="google/gemini-2.5-flash-lite",
        embedding_model="qwen/qwen3-embedding-8b",
        rerank_model="qwen/qwen3-reranker-8b",
        decide_model="typesafe/jev-1.13",
    ),
    # The hosted account has no embedding or rerank upstream (otari-ai#1036).
    # No api_base override: OTARI_AI_TOKEN selects platform mode; the integration
    # fixtures skip the provider when neither a token nor an endpoint is configured.
    LLMProvider.OTARI: ProviderTestConfig(
        # otari routes provider:model; anthropic is the only upstream the test account serves reliably.
        completion_model="anthropic:claude-haiku-4-5",
        # No anthropic model via otari surfaces reasoning content (tested haiku/sonnet/opus, even
        # with reasoning_effort set: OpenAI reasoning_effort is not mapped to Anthropic extended
        # thinking). gpt-oss-120b does emit reasoning, which needs the otari SDK reasoning-string
        # fix (mozilla-ai/otari#145) to deserialize.
        reasoning_model="nebius:openai/gpt-oss-120b",
    ),
    LLMProvider.PERPLEXITY: ProviderTestConfig(
        completion_model="sonar",
    ),
    LLMProvider.PORTKEY: ProviderTestConfig(
        completion_model="@any-llm-test/gpt-4.1-mini",
        # Nebius removed Qwen3.5-397B-A17B on 2026-11-09
        # (https://docs.tokenfactory.nebius.com/november-2026-deprecation-notice).
        reasoning_model="@nebius-any-llm/openai/gpt-oss-120b",
    ),
    LLMProvider.SAGEMAKER: ProviderTestConfig(
        completion_model="<sagemaker_endpoint_name>",
        embedding_model="<sagemaker_endpoint_name>",
    ),
    LLMProvider.SAMBANOVA: ProviderTestConfig(
        completion_model="gpt-oss-120b",
        reasoning_model="gpt-oss-120b",
        image_model="gemma-4-31B-it",
        embedding_model="Meta-Llama-3.1-8B-Instruct",
    ),
    LLMProvider.TELNYX: ProviderTestConfig(
        completion_model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        reasoning_model="moonshotai/Kimi-K2.6",
    ),
    # Together's serverless tier has no rerank model available to the CI key.
    # See RERANK_INFRA_NOT_CONFIGURED_IN_CI in tests/integration/test_rerank.py.
    LLMProvider.TOGETHER: ProviderTestConfig(
        completion_model="Qwen/Qwen3.5-9B",
        # Together removed gpt-oss-20b from serverless on 2026-09-15 and gpt-oss-120b on
        # 2026-12-09, both with the 400 "Unable to access non-serverless model". DeepSeek-V4.1-Flash
        # is the serverless reasoning model this suite already exercises on Together (see
        # _CACHING_MODELS and HOSTED_MODELS), it takes reasoning_effort, and TogetherProvider reads
        # the trace from either the `reasoning` or the `reasoning_content` field.
        reasoning_model="deepseek-ai/DeepSeek-V4.1-Flash",
        embedding_model="intfloat/multilingual-e5-large-instruct",
        video_model="ByteDance/Seedance-2.0",
        client_config={"timeout": 10},
    ),
    LLMProvider.TYPESAFE: ProviderTestConfig(
        decide_model="jev-latest",
    ),
    LLMProvider.VERDA: ProviderTestConfig(
        completion_model="deepseek-4-1-flash-1017",
        # Always reasons, so reasoning content comes back whatever effort is asked for.
        reasoning_model="glm-5-4",
    ),
    LLMProvider.VERTEXAI: ProviderTestConfig(
        completion_model="gemini-3-flash-preview",
        reasoning_model="gemini-2.5-flash",
        embedding_model="gemini-embedding-001",
    ),
    LLMProvider.VLLM: ProviderTestConfig(
        completion_model="Qwen/Qwen2.5-0.5B-Instruct",
        reasoning_model="N/A",
        client_config={"api_base": "http://127.0.0.1:8080/v1"},
    ),
    LLMProvider.VOYAGE: ProviderTestConfig(
        embedding_model="voyage-3.5-lite",
        # rerank-3/rerank-3-lite are still in preview; 2.5-lite is the current GA latency model.
        rerank_model="rerank-2.5-lite",
        client_config={"timeout": 10},
    ),
    LLMProvider.WATSONX: ProviderTestConfig(
        completion_model="ibm/granite-3-8b-instruct",
        image_model="meta-llama/llama-guard-3-11b-vision",
        client_config={
            "api_base": "https://us-south.ml.cloud.ibm.com",
            "project_id": "5b083ace-95a6-4f95-a0a0-d4c5d9e98ca0",
        },
    ),
    LLMProvider.XAI: ProviderTestConfig(
        completion_model="grok-3-mini-latest",
        reasoning_model="grok-3-mini-latest",
        client_config={"timeout": 100},
    ),
    LLMProvider.ZAI: ProviderTestConfig(
        completion_model="glm-4-32b-0414-128k",
        # glm-5.3-flash allows 50 concurrent requests on the CI account (glm-4.5-flash allows 2).
        reasoning_model="glm-5.3-flash",
    ),
}
