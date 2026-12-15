"""Config registry for OpenAI-compatible gateway providers.

Config-only providers (no method overrides, only class attributes on top of
``BaseOpenAIProvider``) are described here as data rows instead of code folders.
The loader in ``AnyLLM`` checks this registry before falling through to the
folder-per-provider import convention, so a registry row resolves through
``AnyLLM.create(...)``, ``AnyLLM.get_provider_class(...)`` and the metadata
APIs like any folder-based provider.

Adding a community gateway means adding one row (plus live verification
evidence in the PR). Removing a dead gateway means deleting its row. See the
provider policy in https://github.com/mozilla-ai/any-llm/issues/1197.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, cast

from typing_extensions import override

from any_llm.providers.openai.base import BaseOpenAIProvider


@dataclass(frozen=True)
class OpenAICompatibleProviderConfig:
    """Everything a config-only OpenAI-compatible provider needs, as data.

    Capability flags default to the conservative gateway baseline (completion,
    streaming and model listing only); rows opt in to anything beyond that.
    A gateway that needs behavior (request/response translation, param remaps,
    or an auth scheme beyond ``api_key_optional``) does not belong in the registry
    and keeps a code folder.
    """

    name: str
    env_api_key_name: str
    provider_documentation_url: str
    api_base: str | None = None
    """Static default endpoint. None for providers whose base URL only comes from
    the env var or an explicit api_base argument (e.g. databricks)."""
    env_api_base_name: str | None = None
    supports_completion: bool = True
    supports_completion_streaming: bool = True
    supports_completion_n: bool = False
    """Whether an ``n`` other than 1 is forwarded. Off, so a row refuses it locally unless its
    gateway is known to return several choices."""
    supports_completion_reasoning: bool = False
    supports_completion_image: bool = False
    supports_completion_pdf: bool = False
    supports_embedding: bool = False
    supports_moderation: bool = False
    supports_list_models: bool = True
    supports_responses: bool = False
    supports_batch: bool = False
    supports_image_generation: bool = False
    supports_rerank: bool = False
    decide_path: str | None = None
    """Path of the System One decisions endpoint, relative to the API base. Setting it
    turns on ``SUPPORTS_DECIDE``; see ``BaseOpenAIProvider.DECIDE_PATH``."""
    supports_decide_image: bool = False
    api_key_optional: bool = False
    """Resolve the key as the explicit argument, then the env var, then the
    ``"no-key-required"`` placeholder, instead of raising ``MissingApiKeyError``.
    For local runners that may serve keyless on a trusted network while still
    accepting a key when one is configured."""


# Rows replicate each migrated provider's effective flags, including values the
# folder-based class inherited from BaseOpenAIProvider defaults (for example
# moderation). Flag corrections are their own change, not part of a migration.
PROVIDER_REGISTRY: dict[str, OpenAICompatibleProviderConfig] = {
    "atlascloud": OpenAICompatibleProviderConfig(
        name="atlascloud",
        api_base="https://api.atlascloud.ai/v1",
        env_api_key_name="ATLASCLOUD_API_KEY",
        env_api_base_name="ATLASCLOUD_API_BASE",
        provider_documentation_url="https://www.atlascloud.ai/docs",
        supports_completion_n=True,
        supports_completion_reasoning=True,
    ),
    "cascadia": OpenAICompatibleProviderConfig(
        name="cascadia",
        api_base="http://localhost:9090/v1",
        env_api_key_name="CASCADIA_API_KEY",
        env_api_base_name="CASCADIA_API_BASE",
        provider_documentation_url="https://cascadia.to",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        api_key_optional=True,
    ),
    "dashscope": OpenAICompatibleProviderConfig(
        name="dashscope",
        api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        env_api_key_name="DASHSCOPE_API_KEY",
        env_api_base_name="DASHSCOPE_API_BASE",
        provider_documentation_url="https://bailian.console.aliyun.com/cn-beijing/?tab=api#/api",
        supports_completion_n=True,
        supports_completion_image=True,
        supports_completion_pdf=True,
        supports_embedding=True,
        supports_moderation=True,
    ),
    "databricks": OpenAICompatibleProviderConfig(
        name="databricks",
        env_api_key_name="DATABRICKS_TOKEN",
        env_api_base_name="DATABRICKS_HOST",
        provider_documentation_url="https://docs.databricks.com/",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_embedding=True,
        supports_moderation=True,
        supports_list_models=False,
    ),
    "doubleword": OpenAICompatibleProviderConfig(
        name="doubleword",
        api_base="https://api.doubleword.ai/v1",
        env_api_key_name="DOUBLEWORD_API_KEY",
        env_api_base_name="DOUBLEWORD_API_BASE",
        provider_documentation_url="https://docs.doubleword.ai/inference-api/realtime-inference",
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_embedding=True,
        supports_responses=True,
    ),
    "kenari": OpenAICompatibleProviderConfig(
        name="kenari",
        api_base="https://kenari.id/v1",
        env_api_key_name="KENARI_API_KEY",
        env_api_base_name="KENARI_API_BASE",
        provider_documentation_url="https://kenari.id/docs",
        supports_completion_n=True,
        supports_completion_reasoning=True,
    ),
    "llamacpp": OpenAICompatibleProviderConfig(
        name="llamacpp",
        api_base="http://127.0.0.1:8080/v1",
        env_api_key_name="LLAMACPP_API_KEY",
        env_api_base_name="LLAMACPP_API_BASE",
        provider_documentation_url="https://github.com/ggml-org/llama.cpp",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_embedding=True,
        supports_moderation=True,
        decide_path="systemone",
        supports_decide_image=True,
        api_key_optional=True,
    ),
    "moonshot": OpenAICompatibleProviderConfig(
        name="moonshot",
        api_base="https://api.moonshot.ai/v1",
        env_api_key_name="MOONSHOT_API_KEY",
        env_api_base_name="MOONSHOT_API_BASE",
        provider_documentation_url="https://platform.moonshot.ai/",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_moderation=True,
    ),
    "mzai": OpenAICompatibleProviderConfig(
        name="mzai",
        api_base="https://platform-api.any-llm.ai/api/v1",
        env_api_key_name="ANY_LLM_KEY",
        env_api_base_name="ANY_LLM_PLATFORM_URL",
        provider_documentation_url="https://any-llm.ai",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_embedding=True,
        supports_moderation=True,
    ),
    "nebius": OpenAICompatibleProviderConfig(
        name="nebius",
        api_base="https://api.tokenfactory.nebius.com/v1",
        env_api_key_name="NEBIUS_API_KEY",
        env_api_base_name="NEBIUS_API_BASE",
        provider_documentation_url="https://docs.tokenfactory.nebius.com/",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_embedding=True,
        supports_moderation=True,
        supports_responses=True,
    ),
    "neosantara": OpenAICompatibleProviderConfig(
        name="neosantara",
        api_base="https://api.neosantara.xyz/v1",
        env_api_key_name="NEOSANTARA_API_KEY",
        env_api_base_name="NEOSANTARA_API_BASE",
        provider_documentation_url="https://docs.neosantara.xyz",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_completion_pdf=True,
        supports_embedding=True,
        supports_moderation=True,
        supports_responses=True,
        supports_batch=True,
        supports_image_generation=True,
    ),
    "ovhcloud": OpenAICompatibleProviderConfig(
        name="ovhcloud",
        api_base="https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        env_api_key_name="OVHCLOUD_API_KEY",
        env_api_base_name="OVHCLOUD_API_BASE",
        provider_documentation_url="https://docs.ovhcloud.com/en/guides/public-cloud/ai-machine-learning/ai-endpoints-getting-started",
        supports_completion_n=True,
        supports_embedding=True,
    ),
    "perplexity": OpenAICompatibleProviderConfig(
        name="perplexity",
        api_base="https://api.perplexity.ai",
        env_api_key_name="PERPLEXITY_API_KEY",
        env_api_base_name="PERPLEXITY_BASE_URL",
        provider_documentation_url="https://docs.perplexity.ai/",
        supports_completion_n=True,
        supports_completion_image=True,
        supports_moderation=True,
        supports_list_models=False,
    ),
    "qiniu": OpenAICompatibleProviderConfig(
        name="qiniu",
        api_base="https://api.qnaigc.com/v1",
        env_api_key_name="QINIU_API_KEY",
        env_api_base_name="QINIU_API_BASE",
        provider_documentation_url="https://developer.qiniu.com/aitokenapi",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_embedding=True,
        supports_moderation=True,
    ),
    "telnyx": OpenAICompatibleProviderConfig(
        name="telnyx",
        api_base="https://api.telnyx.com/v2/ai",
        env_api_key_name="TELNYX_API_KEY",
        env_api_base_name="TELNYX_API_BASE",
        provider_documentation_url="https://developers.telnyx.com/docs/inference/getting-started",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_moderation=True,
    ),
    "tokenhub": OpenAICompatibleProviderConfig(
        name="tokenhub",
        api_base="https://us-api.tokenhub.com/v1",
        env_api_key_name="TOKENHUB_API_KEY",
        env_api_base_name="TOKENHUB_API_BASE",
        provider_documentation_url="https://tokenhub.com/docs",
        supports_completion_n=True,
    ),
    "verda": OpenAICompatibleProviderConfig(
        name="verda",
        api_base="https://inference.verda.com/v1",
        env_api_key_name="VERDA_API_KEY",
        env_api_base_name="VERDA_API_BASE",
        provider_documentation_url="https://docs.verda.com/inference/",
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_responses=True,
    ),
    "vllm": OpenAICompatibleProviderConfig(
        name="vllm",
        api_base="http://localhost:8000/v1",
        env_api_key_name="VLLM_API_KEY",
        env_api_base_name="VLLM_API_BASE",
        provider_documentation_url="https://docs.vllm.ai/",
        supports_completion_n=True,
        supports_completion_reasoning=True,
        supports_completion_image=True,
        supports_embedding=True,
        supports_moderation=True,
        api_key_optional=True,
    ),
}

_class_cache: dict[str, type[BaseOpenAIProvider]] = {}


def get_registry_config(name: str) -> OpenAICompatibleProviderConfig | None:
    """Return the registry row for ``name``, or None if it is not registered."""
    return PROVIDER_REGISTRY.get(name.strip().lower())


def get_registry_provider_class(name: str) -> type[BaseOpenAIProvider]:
    """Return the provider class for a registry row, minting it on first use.

    Classes are cached per row so repeated lookups return the same class object
    (identity checks like ``get_provider_class(name) is AtlascloudProvider``
    keep working). Raises KeyError for names that are not in the registry.
    """
    key = name.strip().lower()
    config = PROVIDER_REGISTRY[key]
    if key not in _class_cache:
        _class_cache[key] = _build_provider_class(config)
    return _class_cache[key]


class _OptionalApiKeyProvider(BaseOpenAIProvider):
    """Base for rows that set ``api_key_optional``.

    A class body rather than a function injected into ``type()`` so that mypy
    checks the signature against ``AnyLLM._verify_and_set_api_key``.
    """

    @override
    def _verify_and_set_api_key(self, api_key: str | None = None) -> str:
        # An explicit key and the env var still win, so the same row works against a
        # runner that does enforce auth (vLLM's --api-key, a reverse proxy).
        return api_key or os.getenv(self.ENV_API_KEY_NAME) or "no-key-required"


def _build_provider_class(config: OpenAICompatibleProviderConfig) -> type[BaseOpenAIProvider]:
    attrs: dict[str, Any] = {
        "PROVIDER_NAME": config.name,
        "PROVIDER_DOCUMENTATION_URL": config.provider_documentation_url,
        "ENV_API_KEY_NAME": config.env_api_key_name,
        "ENV_API_BASE_NAME": config.env_api_base_name,
        "API_BASE": config.api_base,
        "SUPPORTS_COMPLETION": config.supports_completion,
        "SUPPORTS_COMPLETION_STREAMING": config.supports_completion_streaming,
        "SUPPORTS_COMPLETION_N": config.supports_completion_n,
        "SUPPORTS_COMPLETION_REASONING": config.supports_completion_reasoning,
        "SUPPORTS_COMPLETION_IMAGE": config.supports_completion_image,
        "SUPPORTS_COMPLETION_PDF": config.supports_completion_pdf,
        "SUPPORTS_EMBEDDING": config.supports_embedding,
        "SUPPORTS_MODERATION": config.supports_moderation,
        "SUPPORTS_LIST_MODELS": config.supports_list_models,
        "SUPPORTS_RESPONSES": config.supports_responses,
        "SUPPORTS_BATCH": config.supports_batch,
        "SUPPORTS_IMAGE_GENERATION": config.supports_image_generation,
        "SUPPORTS_RERANK": config.supports_rerank,
        "SUPPORTS_DECIDE": config.decide_path is not None,
        "DECIDE_PATH": config.decide_path,
        "SUPPORTS_DECIDE_IMAGE": config.supports_decide_image,
    }
    # The class name follows the same convention as folder-based providers so
    # metadata.class_name is stable across a migration.
    class_name = f"{config.name.capitalize()}Provider"
    base = _OptionalApiKeyProvider if config.api_key_optional else BaseOpenAIProvider
    return cast("type[BaseOpenAIProvider]", type(class_name, (base,), attrs))
