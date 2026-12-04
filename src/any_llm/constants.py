import builtins
from enum import StrEnum

from typing_extensions import override

from any_llm.exceptions import UnsupportedProviderError

INSIDE_NOTEBOOK = hasattr(builtins, "__IPYTHON__")

REASONING_FIELD_NAMES = [
    "reasoning_content",
    "thinking",
    "think",
    "chain_of_thought",
]


class ProviderTier(StrEnum):
    """How far our support promise for a provider goes.

    A support promise, not a statement about code shape: a config-only registry
    row we hold a key for is still verified.
    """

    VERIFIED = "verified"
    """We hold an API key, integration tests run in CI, and we fix breakage."""

    COMMUNITY = "community"
    """Verified live by the contributor at PR time, then community-maintained.
    No CI key, so its integration tests skip in CI."""


class LLMProvider(StrEnum):
    """String enum for supported providers.

    Registry rows without a declared member still resolve by value, so
    ``LLMProvider(name)`` accepts every name ``AnyLLM.get_supported_providers()``
    lists. Iteration covers declared members only, because the enum drives the
    test matrix and a registry-only row has no package or extra to test.
    """

    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"
    AZURE = "azure"
    AZUREANTHROPIC = "azureanthropic"
    AZUREOPENAI = "azureopenai"
    ATLASCLOUD = "atlascloud"
    CASCADIA = "cascadia"
    CEREBRAS = "cerebras"
    COHERE = "cohere"
    DATABRICKS = "databricks"
    DEEPSEEK = "deepseek"
    FIREWORKS = "fireworks"
    GEMINI = "gemini"
    GITHUB = "github"
    GMI = "gmi"
    GROQ = "groq"
    HUGGINGFACE = "huggingface"
    INCEPTION = "inception"
    KENARI = "kenari"
    LINER = "liner"
    LLAMA = "llama"
    LMSTUDIO = "lmstudio"
    LLAMAFILE = "llamafile"
    LLAMACPP = "llamacpp"
    META = "meta"
    MISTRAL = "mistral"
    MOONSHOT = "moonshot"
    MZAI = "mzai"
    NEOSANTARA = "neosantara"
    NEBIUS = "nebius"
    OLLAMA = "ollama"
    OPENAI = "openai"
    OTARI = "otari"
    OPENROUTER = "openrouter"
    PORTKEY = "portkey"
    QINIU = "qiniu"
    REQUESTY = "requesty"
    SAMBANOVA = "sambanova"
    SAGEMAKER = "sagemaker"
    SARVAM = "sarvam"
    TOGETHER = "together"
    VERDA = "verda"
    VERTEXAI = "vertexai"
    VERTEXAIANTHROPIC = "vertexaianthropic"
    VLLM = "vllm"
    VOYAGE = "voyage"
    WATSONX = "watsonx"
    XAI = "xai"
    PERPLEXITY = "perplexity"
    MINIMAX = "minimax"
    DASHSCOPE = "dashscope"
    DEEPINFRA = "deepinfra"
    EDENAI = "edenai"
    ZAI = "zai"
    TELNYX = "telnyx"
    TINFOIL = "tinfoil"
    TRUSTEDROUTER = "trustedrouter"
    TYPESAFE = "typesafe"

    @classmethod
    @override
    def _missing_(cls, value: object) -> "LLMProvider | None":
        if not isinstance(value, str):
            return None
        # Imported lazily: the registry builds on BaseOpenAIProvider, which imports this module.
        from any_llm.providers.registry import PROVIDER_REGISTRY

        if value not in PROVIDER_REGISTRY:
            return None
        cached = _REGISTRY_MEMBERS.get(value)
        if cached is not None:
            return cached
        member = str.__new__(cls, value)
        member._name_ = value.upper()
        member._value_ = value
        # setdefault is atomic, so concurrent first lookups all get whichever member was stored first
        # and identity holds as it does for declared members.
        return _REGISTRY_MEMBERS.setdefault(value, member)

    @classmethod
    def from_string(cls, value: "str | LLMProvider") -> "LLMProvider":
        """Convert a string to a ProviderName enum."""
        if isinstance(value, cls):
            return value

        formatted_value = value.strip().lower()
        try:
            return cls(formatted_value)
        except ValueError as exc:
            from any_llm.any_llm import AnyLLM

            raise UnsupportedProviderError(value, AnyLLM.get_supported_providers()) from exc


_REGISTRY_MEMBERS: dict[str, LLMProvider] = {}


# The single source of truth for the verified tier: the providers CI actually
# holds keys for. `tests/unit/test_provider_tiers.py` asserts this matches the
# EXPECTED_PROVIDERS lists in .github/workflows/tests-integration.yaml, so the
# advertised tier cannot drift from which keys CI really has.
#
# Spelled as LLMProvider members rather than strings: promotion to verified
# requires an enum member anyway (the enum drives the integration test matrix),
# so a typo here fails at import instead of only in the parity test.
VERIFIED_LOCAL_PROVIDERS: frozenset[LLMProvider] = frozenset(
    {
        LLMProvider.OLLAMA,
        LLMProvider.LLAMACPP,
        LLMProvider.LLAMAFILE,
        LLMProvider.LMSTUDIO,
    }
)
"""Local servers CI stands up rather than authenticates against."""

VERIFIED_PROVIDERS: frozenset[str] = VERIFIED_LOCAL_PROVIDERS | frozenset(
    {
        LLMProvider.ANTHROPIC,
        LLMProvider.AZUREOPENAI,
        LLMProvider.BEDROCK,
        LLMProvider.CEREBRAS,
        LLMProvider.DEEPSEEK,
        LLMProvider.FIREWORKS,
        LLMProvider.GEMINI,
        LLMProvider.GROQ,
        LLMProvider.INCEPTION,
        LLMProvider.MISTRAL,
        LLMProvider.MOONSHOT,
        LLMProvider.NEBIUS,
        LLMProvider.OPENAI,
        LLMProvider.OPENROUTER,
        LLMProvider.OTARI,
        # Registry-only, so named by value: resolving it through LLMProvider would import the registry from here.
        "ovhcloud",
        LLMProvider.PORTKEY,
        LLMProvider.TOGETHER,
        LLMProvider.SAMBANOVA,
        LLMProvider.TYPESAFE,
        LLMProvider.VERDA,
        LLMProvider.VOYAGE,
        LLMProvider.XAI,
        LLMProvider.ZAI,
        LLMProvider.MINIMAX,
    }
)


def get_provider_tier(provider_name: str) -> ProviderTier:
    """Return the support tier for a provider name."""
    if provider_name.strip().lower() in VERIFIED_PROVIDERS:
        return ProviderTier.VERIFIED
    return ProviderTier.COMMUNITY
