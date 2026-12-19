# Inspired by https://github.com/andrewyng/aisuite/tree/main/aisuite
from __future__ import annotations

import asyncio
import base64
import importlib
import os
import re
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, TypeVar, cast, overload

import httpx
from openresponses_types import ResponseResource
from pydantic import BaseModel, TypeAdapter

from any_llm._files import FilesMixin
from any_llm.constants import INSIDE_NOTEBOOK, LLMProvider, get_provider_tier
from any_llm.exceptions import (
    AnyLLMError,
    ContentFilterFinishReasonError,
    InvalidRequestError,
    LengthFinishReasonError,
    MissingApiKeyError,
    UnsupportedParameterError,
    UnsupportedProviderError,
)
from any_llm.tools import _flatten_responses_tool, prepare_tools
from any_llm.types.audio import AudioInput, AudioSpeechParams, AudioTranscriptionParams, Transcription
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    CompletionParams,
    ParsedChatCompletion,
    ReasoningEffort,
)
from any_llm.types.decide import Question, QuestionsInput
from any_llm.types.image import ImageEditParams, ImageGenerationParams, ImageInput, ImagesResponse
from any_llm.types.messages import (
    MessageDelta,
    MessageDeltaEvent,
    MessageDeltaUsage,
    MessageResponse,
    MessagesParams,
    MessageStopEvent,
    MessageStreamEvent,
    ParsedBetaMessage,
    ParsedMessage,
    StopReason,
)
from any_llm.types.provider import ProviderMetadata
from any_llm.types.responses import (
    ParsedResponse,
    Response,
    ResponseInput,
    ResponseInputPayload,
    ResponsesParams,
    ResponseStreamEvent,
)
from any_llm.types.video import VideoGenerationParams, VideoJob, VideoOutput
from any_llm.utils.aio import (
    aclose_quietly,
    aclose_sdk_client,
    async_coro_to_sync_iter,
    async_iter_to_sync_iter,
    run_async_in_sync,
)
from any_llm.utils.embedding import check_embedding_inputs
from any_llm.utils.exception_handler import handle_exceptions, provider_exception_handler
from any_llm.utils.structured_output import (
    build_parsed_message,
    is_structured_output_type,
    normalize_output_config,
    parse_json_content,
    parse_responses_output,
)

ResponseFormatT = TypeVar("ResponseFormatT", bound=BaseModel)

# Validated as one mapping, so every invalid question is reported under its name.
_QUESTIONS_ADAPTER: TypeAdapter[dict[str, Question]] = TypeAdapter(dict[str, Question])

# Hosts render DeepSeek V4 and V4.1 with templates that lack some levels: V4's encoding takes
# high and max, V4.1's low, high and max, and some servers add medium or xhigh. The levels they
# lack map as DeepSeek's own API maps them, minimal to low and medium and xhigh to high; low is
# kept, as DeepSeek keeps it, rather than raised to high for V4's encoding.
# https://api-docs.deepseek.com/guides/thinking_mode/
_DEEPSEEK_V4_MODEL = re.compile(r"\bdeepseek-v4(?!\d)", re.IGNORECASE)
_DEEPSEEK_V4_EFFORTS: dict[str, ReasoningEffort] = {"minimal": "low", "medium": "high", "xhigh": "high"}

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Sequence
    from types import TracebackType

    from any_llm.types.batch import Batch, BatchResult
    from any_llm.types.completion import ChatCompletionChunk, CreateEmbeddingResponse, EmbeddingInputs
    from any_llm.types.decide import DecideResponse, JSONContent
    from any_llm.types.model import Model
    from any_llm.types.moderation import ModerationResponse
    from any_llm.types.rerank import RerankResponse


class AnyLLM(FilesMixin, ABC):
    """Provider for the LLM."""

    # === Provider-specific configuration (to be overridden by subclasses) ===
    PROVIDER_NAME: str
    """Must match the name of the provider directory  (case sensitive)"""

    PROVIDER_DOCUMENTATION_URL: str
    """Link to the provider's documentation"""

    ENV_API_KEY_NAME: str
    """Environment variable name for the API key"""

    ENV_API_BASE_NAME: str | None = None
    """Environment variable name for the API base URL. Optional."""

    # === Feature support flags (to be set by subclasses) ===
    SUPPORTS_COMPLETION_STREAMING: bool
    """OpenAI Streaming Completion API"""

    SUPPORTS_COMPLETION: bool
    """OpenAI Completion API"""

    SUPPORTS_COMPLETION_REASONING: bool
    """Reasoning Content attached to Completion API Response"""

    SUPPORTS_COMPLETION_IMAGE: bool
    """Image Support for Completion API"""

    SUPPORTS_COMPLETION_PDF: bool
    """PDF Support for Completion API"""

    SUPPORTS_EMBEDDING: bool
    """OpenAI Embedding API"""

    SUPPORTS_EMBEDDING_IMAGE: bool = False
    """Image content parts in embedding inputs"""

    SUPPORTS_EMBEDDING_AUDIO: bool = False
    """Audio content parts in embedding inputs"""

    SUPPORTS_EMBEDDING_VIDEO: bool = False
    """Video content parts (``file`` parts with a video MIME type) in embedding inputs"""

    SUPPORTS_MODERATION: bool = False
    """OpenAI-compatible moderation API."""

    SUPPORTS_RESPONSES: bool
    """OpenAI Responses API"""

    SUPPORTS_LIST_MODELS: bool
    """OpenAI Models API"""

    SUPPORTS_BATCH: bool
    """OpenAI Batch Completion API"""

    SUPPORTS_IMAGE_GENERATION: bool = False
    """Image Generation API (e.g., OpenAI DALL-E)"""

    SUPPORTS_IMAGE_EDIT: bool = False
    """Image Edit API (e.g., OpenAI gpt-image)"""

    SUPPORTS_AUDIO_TRANSCRIPTION: bool = False
    """Audio Transcription API (e.g., OpenAI Whisper)"""

    SUPPORTS_AUDIO_SPEECH: bool = False
    """Audio Speech / TTS API (e.g., OpenAI TTS)"""

    SUPPORTS_RERANK: bool = False
    """Rerank API - reorder documents by relevance to a query."""

    SUPPORTS_DECIDE: bool = False
    """Decide API - answer named yes/no, choice, and score questions about a state."""

    SUPPORTS_DECIDE_IMAGE: bool = False
    """Decide API - accept images (data URLs) alongside the state."""

    SUPPORTS_VIDEO_GENERATION: bool = False
    """Video generation API - start a video job and poll it (`video_generation`, `retrieve_video`)."""

    SUPPORTS_MESSAGES: bool = True
    """Anthropic Messages API (all providers support it via conversion)"""

    SUPPORTS_MESSAGES_NATIVE: bool = False
    """Whether the provider implements `_amessages` against a real Anthropic Messages
    endpoint, rather than inheriting the Messages-to-Completions bridge.

    A provider that serves only some of its models natively sets this and answers per model
    in `serves_messages_natively`."""

    SUPPORTS_MESSAGES_STRUCTURED_OUTPUT_STREAMING: bool = False
    """Whether a Messages `output_format` type can be streamed by this provider."""

    SUPPORTS_MESSAGES_INFERENCE_GEO: bool = False
    """Whether the Messages API accepts Anthropic's `inference_geo`; other providers reject it."""

    SUPPORTS_COMPLETION_N: bool = False
    """Whether the provider can return more than one choice per request (OpenAI's ``n``).

    ``n=1`` is OpenAI's default, so it is dropped for every provider before conversion. Any
    other value reaches only a provider that sets this flag, and is rejected elsewhere rather
    than silently answered with a single choice.
    """

    SUPPORTS_COMPLETION_RESPONSE_FORMAT: bool = True
    """Whether a chat completion may carry ``response_format``; a provider that clears it rejects one.

    A provider that takes it for only some of its models answers per model in
    `supports_completion_response_format`."""

    PROMPT_CACHE_KEY_SUPPORT: Literal["unsupported", "supported", "passthrough"] = "unsupported"
    """Whether prompt_cache_key is supported, forwarded to a router, or rejected."""

    _READS_CACHE_CONTROL_SIDE_CHANNEL: ClassVar[bool] = False
    """Whether the Messages bridge should pass ``cache_control`` breakpoints in ``extra_content``."""

    _REPLAYS_MESSAGE_REASONING: ClassVar[bool] = False
    """Whether the provider rebuilds its thinking blocks from a replayed message's ``reasoning``.

    A ``ChatCompletionMessage`` in ``messages`` is dumped without ``reasoning`` for every other
    provider, since it is not an OpenAI message field."""

    TIMEOUT_SUPPORT: Literal["unsupported", "native", "mapped"] = "unsupported"
    """How the provider honors a per-request ``timeout`` (in seconds).

    ``native`` providers accept a ``timeout`` keyword on their SDK call and receive it unchanged.
    ``mapped`` providers express timeout differently and translate it in their own conversion.
    ``unsupported`` providers have no per-request timeout, so a caller-supplied value is rejected.
    The default is ``unsupported`` so a new provider must opt in explicitly rather than silently
    mis-send or drop the value.
    """

    MAX_RETRIES_SUPPORT: Literal["unsupported", "native", "mapped"] = "unsupported"
    """How the provider honors the ``max_retries`` client option.

    ``native`` providers pass ``max_retries`` unchanged to an SDK client that accepts it.
    ``mapped`` providers translate it to the SDK's own retry setting in ``_apply_max_retries``.
    ``unsupported`` providers have no client-level retry count, so a caller-supplied value is
    rejected rather than silently dropped.
    """

    API_BASE: str | None = None
    """This is used to set the API base for the provider.
    It is not required but may prove useful for providers that have overridable api bases.
    """

    # === Internal Flag Checks ===
    MISSING_PACKAGES_ERROR: ImportError | None = None
    """Some providers use SDKs that are not installed by default.
    This flag is used to check if the packages are installed before instantiating the provider.
    """

    BUILT_IN_TOOLS: ClassVar[list[Any] | None] = None
    """Some providers have built-in tools that can be used as-is without conversion.
    This should be a list of the allowed built-in tool instances.
    For example, in `gemini` provider, this could include `google.genai.types.Tool`.
    """

    _unified_exceptions: bool | None = None
    """Per-instance override for unified exception conversion.

    ``None`` defers to ``ANY_LLM_UNIFIED_EXCEPTIONS`` at raise time. Declared here so
    every provider carries the attribute even if a subclass skips ``super().__init__``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        *,
        unified_exceptions: bool | None = None,
        max_retries: int | None = None,
        **kwargs: Any,
    ) -> None:
        self._unified_exceptions = unified_exceptions
        self._verify_no_missing_packages()
        if max_retries is not None:
            self._apply_max_retries(self._validate_max_retries(max_retries), kwargs)
        api_key = self._verify_and_set_api_key(api_key)
        api_base = self._resolve_api_base(api_base)
        try:
            self._init_client(api_key=api_key, api_base=api_base, **kwargs)
        except Exception as e:
            provider_exception_handler(self)(e)

    @staticmethod
    def _validate_max_retries(max_retries: int) -> int:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            msg = "max_retries must be a non-negative integer"
            raise ValueError(msg)
        return max_retries

    def _apply_max_retries(self, max_retries: int, client_kwargs: dict[str, Any]) -> None:
        """Translate ``max_retries`` into this provider's client constructor arguments.

        ``mapped`` providers override this method. Settings that ``client_kwargs`` already
        carries in the SDK's own retry format take precedence over ``max_retries``.
        """
        if self.MAX_RETRIES_SUPPORT == "native":
            client_kwargs["max_retries"] = max_retries
            return
        parameter_name = "max_retries"
        additional_message = "Configure retries with the SDK's own client options in client_args instead."
        raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME, additional_message)

    def _verify_no_missing_packages(self) -> None:
        if self.MISSING_PACKAGES_ERROR is not None:
            msg = f"{self.PROVIDER_NAME} required packages are not installed. Please install them with `pip install any-llm-sdk[{self.PROVIDER_NAME}]`. Specific error message: {self.MISSING_PACKAGES_ERROR}"
            raise ImportError(msg) from self.MISSING_PACKAGES_ERROR

    def _verify_and_set_api_key(self, api_key: str | None = None) -> str | None:
        # Standardized API key handling. Splitting into its own function so that providers
        # can easily override this method if they don't want verification (for instance, LMStudio)
        if not api_key:
            api_key = os.getenv(self.ENV_API_KEY_NAME)

        if not api_key:
            raise MissingApiKeyError(self.PROVIDER_NAME, self.ENV_API_KEY_NAME)
        return api_key

    def _resolve_api_base(self, api_base: str | None = None) -> str | None:
        """Resolve API base URL from parameter or environment variable.

        Resolution order:
        1. Explicit api_base parameter (if provided)
        2. Environment variable (if ENV_API_BASE_NAME is defined and set)
        3. None (allowing _init_client to use API_BASE class default)
        """
        if api_base:
            return api_base
        if self.ENV_API_BASE_NAME:
            return os.getenv(self.ENV_API_BASE_NAME)
        return None

    @classmethod
    def create(
        cls,
        provider: str | LLMProvider,
        api_key: str | None = None,
        api_base: str | None = None,
        *,
        unified_exceptions: bool | None = None,
        max_retries: int | None = None,
        **kwargs: Any,
    ) -> AnyLLM:
        """Create a provider instance using the given provider name and config.

        Args:
            provider: The provider name (e.g., 'openai', 'anthropic')
            api_key: API key for the provider
            api_base: Base URL for the provider API
            unified_exceptions: Convert provider exceptions for this instance when True,
                or preserve them when False. None (default) uses ANY_LLM_UNIFIED_EXCEPTIONS.
            max_retries: How many times the provider's SDK client retries a failed request
                (0 disables retries). None (default) keeps the SDK's own default. Raises
                UnsupportedParameterError for providers whose SDK has no retry count to set.
            **kwargs: Additional provider-specific arguments

        Returns:
            Provider instance for the specified provider

        """
        return cls._create_provider(
            provider,
            api_key=api_key,
            api_base=api_base,
            unified_exceptions=unified_exceptions,
            max_retries=max_retries,
            **kwargs,
        )

    @classmethod
    def create_openai_compatible(
        cls,
        name: str,
        api_base: str,
        api_key: str | None = None,
        *,
        allow_env_api_key: bool = True,
        **kwargs: Any,
    ) -> AnyLLM:
        """Create a provider for an arbitrary OpenAI-compatible endpoint.

        This is the supported way to use any-llm with a gateway that does not have a
        dedicated provider entry. The returned provider reports ``name`` as its
        identity rather than masquerading as ``openai``, and is usable exactly like a
        provider from ``AnyLLM.create`` (``.completion(...)``, ``.list_models()``, ...).

        Args:
            name: Identifier for the endpoint (e.g. ``"mygateway"``). Reported as the provider name.
            api_base: Base URL of the OpenAI-compatible endpoint (e.g. ``"https://mygateway.example/v1"``).
            api_key: API key, if the endpoint requires one. Optional for keyless local servers.
            allow_env_api_key: Whether a call carrying no ``api_key`` may fall back to the
                ``OPENAI_COMPATIBLE_API_KEY`` environment variable. Set ``False`` when the
                endpoint is not the caller's own choice, so that the deployment's key is
                never sent to it.
            **kwargs: Additional provider arguments. ``unified_exceptions`` is consumed by the
                provider; everything else is forwarded to the underlying OpenAI client.

        Returns:
            A provider instance bound to the given endpoint.

        """
        from any_llm.providers.openai.custom import OpenAICompatibleProvider, _NoEnvApiKeyProvider

        if not name.strip():
            msg = "name must be a non-empty identifier for the endpoint."
            raise ValueError(msg)

        # Mint a per-name subclass so the chosen identity flows through both instance
        # access (self.PROVIDER_NAME) and the get_provider_metadata() classmethod, which
        # reads cls.PROVIDER_NAME. The class __name__ stays stable for metadata.class_name.
        provider_cls = cast(
            "type[OpenAICompatibleProvider]",
            type(
                "OpenAICompatibleProvider",
                (OpenAICompatibleProvider if allow_env_api_key else _NoEnvApiKeyProvider,),
                {"PROVIDER_NAME": name},
            ),
        )
        return provider_cls(api_base=api_base, api_key=api_key, **kwargs)

    @classmethod
    def _create_provider(
        cls, provider_key: str | LLMProvider, api_key: str | None = None, api_base: str | None = None, **kwargs: Any
    ) -> AnyLLM:
        """Dynamically load and create an instance of a provider.

        Registry rows (config-only OpenAI-compatible gateways) resolve first;
        everything else falls through to the folder-per-provider naming convention.
        """
        registry_class = cls._get_registry_provider_class(provider_key)
        if registry_class is not None:
            return registry_class(api_key=api_key, api_base=api_base, **kwargs)

        # Resolve through the shared resolver so the unsupported-provider error lists
        # registry gateways too, not just the enum.
        provider_key = str(cls.resolve_provider_key(provider_key))

        provider_class_name = f"{provider_key.capitalize()}Provider"
        provider_module_name = f"{provider_key}"

        module_path = f"any_llm.providers.{provider_module_name}"

        try:
            module = importlib.import_module(module_path)
        except ImportError as e:
            msg = f"Could not import module {module_path}: {e!s}. Please ensure the provider is supported by doing AnyLLM.get_supported_providers()"
            raise ImportError(msg) from e

        provider_class: type[AnyLLM] = getattr(module, provider_class_name)

        return provider_class(api_key=api_key, api_base=api_base, **kwargs)

    @staticmethod
    def _get_registry_provider_class(provider_key: str | LLMProvider) -> type[AnyLLM] | None:
        """Resolve a provider key against the config registry, or None if not registered.

        Imported lazily because the registry builds on BaseOpenAIProvider, which
        imports this module.
        """
        from any_llm.providers.registry import get_registry_config, get_registry_provider_class

        key = provider_key.value if isinstance(provider_key, LLMProvider) else provider_key
        if get_registry_config(key) is None:
            return None
        return get_registry_provider_class(key)

    @classmethod
    def get_provider_class(cls, provider_key: str | LLMProvider) -> type[AnyLLM]:
        """Get the provider class without instantiating it.

        Args:
            provider_key: The provider key (e.g., 'anthropic', 'openai')

        Returns:
            The provider class

        """
        registry_class = cls._get_registry_provider_class(provider_key)
        if registry_class is not None:
            return registry_class

        # Resolve through the shared resolver so the unsupported-provider error lists
        # registry gateways too, not just the enum.
        provider_key = str(cls.resolve_provider_key(provider_key))

        provider_class_name = f"{provider_key.capitalize()}Provider"
        provider_module_name = f"{provider_key}"

        module_path = f"any_llm.providers.{provider_module_name}"

        try:
            module = importlib.import_module(module_path)
        except ImportError as e:
            msg = f"Could not import module {module_path}: {e!s}. Please ensure the provider is supported by doing AnyLLM.get_supported_providers()"
            raise ImportError(msg) from e

        provider_class: type[AnyLLM] = getattr(module, provider_class_name)
        return provider_class

    @staticmethod
    def get_registry_provider_names() -> list[str]:
        """Names of config-only gateways that exist only as registry rows.

        Registry rows do not need an ``LLMProvider`` member, so these names are
        absent from the enum and have to be added to any enumeration of
        providers explicitly.
        """
        from any_llm.providers.registry import PROVIDER_REGISTRY

        enum_values = {provider.value for provider in LLMProvider}
        return sorted(name for name in PROVIDER_REGISTRY if name not in enum_values)

    @classmethod
    def get_supported_providers(cls) -> list[str]:
        """Get a list of supported provider keys.

        Includes registry-only gateways, which ``LLMProvider(name)`` resolves
        even though enum iteration does not list them.
        """
        return [provider.value for provider in LLMProvider] + cls.get_registry_provider_names()

    @classmethod
    def resolve_provider_key(cls, provider_key: str | LLMProvider) -> str | LLMProvider:
        """Resolve a provider key to its ``LLMProvider`` member.

        Registry rows without a declared member resolve too, through
        ``LLMProvider``'s value lookup.

        Raises:
            UnsupportedProviderError: The key is neither an enum member nor a
                registry row.

        """
        if isinstance(provider_key, LLMProvider):
            return provider_key
        # Match LLMProvider.from_string's normalization so both resolution paths
        # accept the same spellings.
        try:
            return LLMProvider(provider_key.strip().lower())
        except ValueError:
            raise UnsupportedProviderError(provider_key, cls.get_supported_providers()) from None

    @classmethod
    def get_all_provider_metadata(cls) -> list[ProviderMetadata]:
        """Get metadata for all supported providers.

        Returns:
            List of dictionaries containing provider metadata

        """
        providers: list[ProviderMetadata] = []
        for provider_key in cls.get_supported_providers():
            provider_class = cls.get_provider_class(provider_key)
            metadata = provider_class.get_provider_metadata()
            providers.append(metadata)

        # Sort providers by name
        providers.sort(key=lambda x: x.name)
        return providers

    @classmethod
    def get_provider_enum(cls, provider_key: str) -> LLMProvider:
        """Convert a provider key to an LLMProvider, normalizing case and surrounding whitespace."""
        if not isinstance(provider_key, str):
            raise UnsupportedProviderError(provider_key, cls.get_supported_providers())
        try:
            return LLMProvider.from_string(provider_key)
        except UnsupportedProviderError as exc:
            raise UnsupportedProviderError(provider_key, cls.get_supported_providers()) from exc

    @classmethod
    def split_model_provider(cls, model: str, *, stacklevel: int = 3) -> tuple[str | LLMProvider, str]:
        """Extract the provider key from the model identifier.

        Supports both new format 'provider:model' (e.g., 'mistral:mistral-small')
        and legacy format 'provider/model' (e.g., 'mistral/mistral-small').

        The legacy format will be deprecated in version 1.0. Its warning points
        ``stacklevel`` frames up, at the caller of the function that called this
        one; a helper in between should raise it by one.

        The provider is returned as an ``LLMProvider`` member, registry-only
        gateways included.
        """
        colon_index = model.find(":")
        slash_index = model.find("/")

        # Determine which delimiter comes first
        if colon_index != -1 and (slash_index == -1 or colon_index < slash_index):
            # The colon came first, so it's using the new syntax.
            provider, model_name = model.split(":", 1)
        elif slash_index != -1:
            # Slash comes first, so it's the legacy syntax
            warnings.warn(
                f"Model format 'provider/model' is deprecated and will be removed in version 1.0. "
                f"Please use 'provider:model' format instead. Got: '{model}'",
                DeprecationWarning,
                stacklevel=stacklevel,
            )
            provider, model_name = model.split("/", 1)
        else:
            msg = f"Invalid model format. Expected 'provider:model' or 'provider/model', got '{model}'"
            raise ValueError(msg)

        if not provider or not model_name:
            msg = f"Invalid model format. Expected 'provider:model' or 'provider/model', got '{model}'"
            raise ValueError(msg)
        return cls.resolve_provider_key(provider), model_name

    @staticmethod
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    def _convert_completion_response(response: Any) -> ChatCompletion:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    @abstractmethod
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    def _convert_rerank_params(model: str, query: str, documents: list[str], **kwargs: Any) -> dict[str, Any]:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    def _convert_rerank_response(response: Any) -> RerankResponse:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    def _classify_exception(exception: Exception) -> type[AnyLLMError] | None:
        """Pick the unified exception class for an SDK exception, or None to use the shared classification.

        Override when the SDK's exception types say more than its status and message do,
        for example an error the SDK raises before sending anything. A class the shared
        classification never picks, or an exception raised here, falls back to it.
        """
        return None

    @classmethod
    def get_provider_metadata(cls) -> ProviderMetadata:
        """Get provider metadata without requiring instantiation.

        Returns:
            Dictionary containing provider metadata including name, environment variable,
            documentation URL, and class name.

        """
        return ProviderMetadata(
            name=cls.PROVIDER_NAME,
            tier=get_provider_tier(cls.PROVIDER_NAME),
            env_key=cls.ENV_API_KEY_NAME,
            env_api_base=cls.ENV_API_BASE_NAME,
            doc_url=cls.PROVIDER_DOCUMENTATION_URL,
            streaming=cls.SUPPORTS_COMPLETION_STREAMING,
            reasoning=cls.SUPPORTS_COMPLETION_REASONING,
            completion=cls.SUPPORTS_COMPLETION,
            image=cls.SUPPORTS_COMPLETION_IMAGE,
            pdf=cls.SUPPORTS_COMPLETION_PDF,
            embedding=cls.SUPPORTS_EMBEDDING,
            embedding_image=cls.SUPPORTS_EMBEDDING_IMAGE,
            embedding_audio=cls.SUPPORTS_EMBEDDING_AUDIO,
            embedding_video=cls.SUPPORTS_EMBEDDING_VIDEO,
            moderation=cls.SUPPORTS_MODERATION,
            responses=cls.SUPPORTS_RESPONSES,
            list_models=cls.SUPPORTS_LIST_MODELS,
            batch_completion=cls.SUPPORTS_BATCH,
            image_generation=cls.SUPPORTS_IMAGE_GENERATION,
            image_edit=cls.SUPPORTS_IMAGE_EDIT,
            audio_transcription=cls.SUPPORTS_AUDIO_TRANSCRIPTION,
            audio_speech=cls.SUPPORTS_AUDIO_SPEECH,
            rerank=cls.SUPPORTS_RERANK,
            decide=cls.SUPPORTS_DECIDE,
            video_generation=cls.SUPPORTS_VIDEO_GENERATION,
            files=bool(cls.SUPPORTED_FILE_OPERATIONS),
            file_operations=tuple(sorted(cls.SUPPORTED_FILE_OPERATIONS)),
            messages=cls.SUPPORTS_MESSAGES,
            messages_native=cls.SUPPORTS_MESSAGES_NATIVE,
            class_name=cls.__name__,
        )

    @classmethod
    def serves_messages_natively(cls, model: str) -> bool:
        """Whether this provider serves `model` through a real Anthropic Messages endpoint.

        Only those requests keep what the Messages-to-Completions bridge cannot carry, such as
        `betas` and `context_management`.

        Args:
            model: The provider's own model id, without a ``provider:`` prefix.

        """
        return cls.SUPPORTS_MESSAGES_NATIVE

    @classmethod
    def supports_completion_response_format(cls, model: str) -> bool:
        """Whether a chat completion for `model` may carry ``response_format``.

        When this is False, a request with one raises `UnsupportedParameterError` before it
        reaches the provider, so a caller can leave the parameter out instead.

        Args:
            model: The provider's own model id, without a ``provider:`` prefix.

        """
        return cls.SUPPORTS_COMPLETION_RESPONSE_FORMAT

    @abstractmethod
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    def _owned_clients(self) -> list[object]:
        """Return the SDK clients (or nested providers) this provider created and must close.

        Most providers keep a single SDK client in ``self.client``. Providers that hold more, or
        that wrap a client the caller passed in, override this.
        """
        # ``client`` is set by each provider's _init_client and is not declared on the base class.
        client = vars(self).get("client")
        return [] if client is None else [client]

    async def aclose(self) -> None:
        """Close the SDK clients this provider holds, on the running event loop.

        SDK clients own connection pools bound to the event loop they were first used on. Call
        this (or use the provider as an ``async with`` block) before that loop ends; otherwise the
        clients are closed later by the garbage collector, on whatever loop is running then, which
        fails with ``RuntimeError: Event loop is closed``. Every client is closed even if one of
        them fails, and the first failure is raised afterwards. Do not send requests through the
        provider once it is closed; create a new one instead.
        """
        first_error: Exception | None = None
        seen: set[int] = set()
        for client in self._owned_clients():
            if id(client) in seen:
                continue
            seen.add(id(client))
            try:
                if isinstance(client, AnyLLM):
                    await client.aclose()
                else:
                    await aclose_sdk_client(client)
            except Exception as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    # Overloads let type checkers narrow the return type based on response_format and stream.
    # The implementation only declares these discriminating params; everything else
    # passes through via **kwargs to acompletion().
    @overload
    def completion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        response_format: type[ResponseFormatT],
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ParsedChatCompletion[ResponseFormatT]: ...

    @overload
    def completion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        stream: Literal[True],
        **kwargs: Any,
    ) -> Iterator[ChatCompletionChunk]: ...

    @overload
    def completion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        response_format: dict[str, Any] | None = ...,
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ChatCompletion: ...

    @overload
    def completion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        response_format: dict[str, Any] | type | None = ...,
        stream: bool | None = ...,
        **kwargs: Any,
    ) -> ChatCompletion | Iterator[ChatCompletionChunk] | ParsedChatCompletion[Any]: ...

    def completion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        response_format: dict[str, Any] | type | None = None,
        stream: bool | None = None,
        prompt_cache_key: str | None = None,
        service_tier: str | None = None,
        timeout: float | None = None,
        allow_running_loop: bool | None = None,
        **kwargs: Any,
    ) -> ChatCompletion | Iterator[ChatCompletionChunk] | ParsedChatCompletion[Any]:
        """Create a chat completion synchronously.

        See [AnyLLM.acompletion][any_llm.any_llm.AnyLLM.acompletion]
        """
        if allow_running_loop is None:
            allow_running_loop = INSIDE_NOTEBOOK
        if stream:
            return async_coro_to_sync_iter(
                self.acompletion(
                    model=model,
                    messages=messages,
                    response_format=response_format,
                    stream=stream,
                    prompt_cache_key=prompt_cache_key,
                    service_tier=service_tier,
                    timeout=timeout,
                    **kwargs,
                ),
                allow_running_loop=allow_running_loop,
            )

        response = run_async_in_sync(
            self.acompletion(
                model=model,
                messages=messages,
                response_format=response_format,
                stream=stream,
                prompt_cache_key=prompt_cache_key,
                service_tier=service_tier,
                timeout=timeout,
                **kwargs,
            ),
            allow_running_loop=allow_running_loop,
        )
        if isinstance(response, ChatCompletion):
            return response

        return async_iter_to_sync_iter(response, allow_running_loop=allow_running_loop)

    # Overloads let type checkers narrow the return type based on response_format and stream.
    @overload
    async def acompletion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        response_format: type[ResponseFormatT],
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ParsedChatCompletion[ResponseFormatT]: ...

    @overload
    async def acompletion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        stream: Literal[True],
        **kwargs: Any,
    ) -> AsyncIterator[ChatCompletionChunk]: ...

    @overload
    async def acompletion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        response_format: dict[str, Any] | None = ...,
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ChatCompletion: ...

    @overload
    async def acompletion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        response_format: dict[str, Any] | type | None = ...,
        stream: bool | None = ...,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk] | ParsedChatCompletion[Any]: ...

    @handle_exceptions(wrap_streaming=True)
    async def acompletion(
        self,
        model: str,
        messages: list[dict[str, Any] | ChatCompletionMessage],
        *,
        tools: list[dict[str, Any] | Callable[..., Any]] | Any | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | type | None = None,
        stream: bool | None = None,
        n: int | None = None,
        stop: str | list[str] | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        seed: int | None = None,
        user: str | None = None,
        session_label: str | None = None,
        parallel_tool_calls: bool | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        logit_bias: dict[str, float] | None = None,
        stream_options: dict[str, Any] | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = "auto",
        prompt_cache_key: str | None = None,
        service_tier: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109  # forwarded to the provider SDK, which owns the timeout
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk] | ParsedChatCompletion[Any]:
        """Create a chat completion asynchronously.

        Args:
            model: Model identifier for the chosen provider (e.g., model='gpt-4.1-mini' for LLMProvider.OPENAI).
            messages: List of messages for the conversation
            tools: List of tools for tool calling. Can be Python callables or OpenAI tool format dicts
            tool_choice: Controls which tools the model can call
            temperature: Controls randomness in the response (0.0 to 2.0)
            top_p: Controls diversity via nucleus sampling (0.0 to 1.0)
            max_tokens: Maximum number of tokens to generate
            response_format: Format specification for the response
            stream: Whether to stream the response
            n: Number of completions to generate
            stop: Stop sequences for generation
            presence_penalty: Penalize new tokens based on presence in text
            frequency_penalty: Penalize new tokens based on frequency in text
            seed: Random seed for reproducible results
            user: Unique identifier for the end user
            session_label: Deprecated, no longer used. Previously used for platform traces.
            parallel_tool_calls: Whether to allow parallel tool calls
            logprobs: Include token-level log probabilities in the response
            top_logprobs: Number of alternatives to return when logprobs are requested
            logit_bias: Bias the likelihood of specified tokens during generation
            stream_options: Additional options controlling streaming behavior
            max_completion_tokens: Maximum number of tokens for the completion
            reasoning_effort: Reasoning effort level for models that support it. "auto" will map to each provider's default.
            prompt_cache_key: A key to use when reading from or writing to a provider's prompt cache.
            service_tier: The service tier to use for this request.
            timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
                An explicit ``None`` is treated the same as omitting it (the provider's default
                applies), so it cannot request an unbounded timeout. Providers that have no
                per-request timeout raise `UnsupportedParameterError`; set a timeout on their
                client via `client_args` instead.
            **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

        Returns:
            The completion response from the provider

        """
        prepared_tools = None
        if tools:
            prepared_tools = prepare_tools(tools, built_in_tools=self.BUILT_IN_TOOLS)

        processed_messages: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, ChatCompletionMessage):
                # Dump the message but exclude the extra field that we extend from OpenAI Spec,
                # unless the provider turns it back into the thinking block it must be sent.
                exclude = set() if self._REPLAYS_MESSAGE_REASONING else {"reasoning"}
                processed_messages.append(message.model_dump(exclude_none=True, exclude=exclude))
            else:
                processed_messages.append(message)

        params = CompletionParams(
            model_id=model,
            messages=processed_messages,
            tools=prepared_tools,
            tool_choice=tool_choice,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            response_format=response_format,
            stream=stream,
            n=self._validate_n(n, model),
            stop=stop,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            user=user,
            parallel_tool_calls=parallel_tool_calls,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            logit_bias=logit_bias,
            stream_options=stream_options,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=self._reasoning_effort_for_model(reasoning_effort, model),
            prompt_cache_key=prompt_cache_key,
            service_tier=service_tier,
        )

        self._validate_prompt_cache_key(prompt_cache_key)
        self._validate_and_forward_timeout(timeout, kwargs)
        result = await self._acompletion(params, **kwargs)

        if is_structured_output_type(response_format):
            if isinstance(result, ParsedChatCompletion):
                parsed_completion = result
            elif isinstance(result, ChatCompletion):
                parsed_completion = ParsedChatCompletion.model_validate(result, from_attributes=True)
            else:
                return result

            for choice in parsed_completion.choices:
                if choice.message.parsed is not None:
                    continue
                if choice.finish_reason == "length":
                    raise LengthFinishReasonError(completion=parsed_completion)
                if choice.finish_reason == "content_filter":
                    raise ContentFilterFinishReasonError(completion=parsed_completion)
                if choice.message.content and not choice.message.refusal:
                    choice.message.parsed = parse_json_content(response_format, choice.message.content)
            return parsed_completion

        return result

    def _supports_completion_n(self, model: str) -> bool:
        """Whether ``model`` can return more than one choice; override when it varies by model."""
        return self.SUPPORTS_COMPLETION_N

    def _validate_n(self, n: int | None, model: str) -> int | None:
        if n is None or n == 1:
            return None
        if not self._supports_completion_n(model):
            parameter_name = "n"
            additional_message = f"{self.PROVIDER_NAME} returns one choice per request; omit n or set it to 1."
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME, additional_message)
        return n

    def _reasoning_effort_for_model(
        self, reasoning_effort: ReasoningEffort | None, model: str
    ) -> ReasoningEffort | None:
        """The level ``model`` accepts in place of ``reasoning_effort``.

        Any host serving DeepSeek V4 or V4.1 renders it with a chat template that lacks some
        levels, so they are mapped by model name rather than per provider.
        """
        if reasoning_effort is not None and _DEEPSEEK_V4_MODEL.search(model):
            return _DEEPSEEK_V4_EFFORTS.get(reasoning_effort, reasoning_effort)
        return reasoning_effort

    def _validate_prompt_cache_key(self, prompt_cache_key: str | None) -> None:
        if prompt_cache_key is not None and self.PROMPT_CACHE_KEY_SUPPORT == "unsupported":
            parameter_name = "prompt_cache_key"
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)

    def _validate_and_forward_timeout(self, timeout: float | None, kwargs: dict[str, Any]) -> None:
        """Route a per-request ``timeout`` (in seconds) to the provider, or reject it.

        The timeout rides ``kwargs`` rather than ``CompletionParams`` because providers apply it
        differently: ``native`` providers pass it to the SDK unchanged, and ``mapped`` providers
        translate it in their own conversion.
        An ``unsupported`` provider has no per-request timeout, so a caller-supplied value is
        rejected rather than silently dropped or mis-sent into the request body.
        An explicit ``None`` is treated as unset, leaving the provider default in place, so an
        unbounded timeout is not expressible through this parameter.
        """
        if timeout is None:
            return
        if self.TIMEOUT_SUPPORT == "unsupported":
            parameter_name = "timeout"
            additional_message = "Set it on the client via client_args instead."
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME, additional_message)
        kwargs["timeout"] = timeout

    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        if not self.SUPPORTS_COMPLETION:
            msg = "Provider doesn't support completion."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _acompletion method"
        raise NotImplementedError(msg)

    def messages(
        self,
        *,
        allow_running_loop: bool | None = None,
        prompt_cache_key: str | None = None,
        service_tier: str | None = None,
        safeguards: list[dict[str, Any]] | None = None,
        context_management: dict[str, Any] | None = None,
        betas: list[str] | None = None,
        container: str | dict[str, Any] | None = None,
        inference_geo: str | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | Iterator[MessageStreamEvent]:
        """Create a message using the Anthropic Messages API synchronously.

        With `stream=True` the request is opened lazily on the first iteration, so errors
        raised while opening it (a rejected `output_format` combination, an unsupported
        `context_management`/`betas` request, or a provider auth or connection failure)
        surface from the first `next()` rather than from this call. This matches
        [AnyLLM.completion][any_llm.any_llm.AnyLLM.completion] and
        [AnyLLM.responses][any_llm.any_llm.AnyLLM.responses]; wrap the iteration rather
        than the call to catch them.

        See [AnyLLM.amessages][any_llm.any_llm.AnyLLM.amessages]
        """
        if allow_running_loop is None:
            allow_running_loop = INSIDE_NOTEBOOK
        if kwargs.get("stream"):
            return async_coro_to_sync_iter(
                cast(
                    "Coroutine[Any, Any, AsyncIterator[MessageStreamEvent]]",
                    self.amessages(
                        prompt_cache_key=prompt_cache_key,
                        service_tier=service_tier,
                        safeguards=safeguards,
                        context_management=context_management,
                        betas=betas,
                        container=container,
                        inference_geo=inference_geo,
                        timeout=timeout,
                        **kwargs,
                    ),
                ),
                allow_running_loop=allow_running_loop,
            )

        response = run_async_in_sync(
            self.amessages(
                prompt_cache_key=prompt_cache_key,
                service_tier=service_tier,
                safeguards=safeguards,
                context_management=context_management,
                betas=betas,
                container=container,
                inference_geo=inference_geo,
                timeout=timeout,
                **kwargs,
            ),
            allow_running_loop=allow_running_loop,
        )
        if isinstance(response, (MessageResponse, ParsedMessage, ParsedBetaMessage)):
            return response
        return async_iter_to_sync_iter(response, allow_running_loop=allow_running_loop)

    @handle_exceptions(wrap_streaming=True)
    async def amessages(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        *,
        system: str | list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stream: bool | None = None,
        stop_sequences: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        thinking: dict[str, Any] | None = None,
        cache_control: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
        service_tier: str | None = None,
        safeguards: list[dict[str, Any]] | None = None,
        context_management: dict[str, Any] | None = None,
        betas: list[str] | None = None,
        container: str | dict[str, Any] | None = None,
        inference_geo: str | None = None,
        output_format: type | dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109  # forwarded to the provider SDK, which owns the timeout
        **kwargs: Any,
    ) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
        """Create a message using the Anthropic Messages API asynchronously.

        All providers support this via automatic conversion to/from Chat Completions.
        The Anthropic provider uses a native pass-through for efficiency.

        Args:
            model: Model identifier for the chosen provider.
            messages: List of messages in Anthropic format.
            max_tokens: Maximum number of tokens to generate.
            system: System prompt (string or list of content blocks with optional cache_control).
            temperature: Controls randomness. Anthropic deprecates this for current Claude models.
            top_p: Controls nucleus sampling. Anthropic deprecates this for current Claude models.
            top_k: Restricts sampling to the top K options. Anthropic deprecates this for current Claude models.
            stream: Whether to stream the response.
            stop_sequences: Custom stop sequences.
            tools: List of tools in Anthropic format.
            tool_choice: Controls which tool the model uses.
            metadata: Request metadata.
            thinking: Thinking/reasoning configuration.
            cache_control: Cache control configuration for prompt caching.
            prompt_cache_key: A key to use when reading from or writing to a provider's prompt cache.
            service_tier: The service tier to use for this request.
            safeguards: Server-side auto-mode safeguards, such as
                `{"type": "dangerous_tool_use"}`. Anthropic judges the tool calls in the
                response and reports its verdicts in `safeguard_results`. Requires a provider
                with a native Anthropic Messages API.
            context_management: Anthropic context management configuration. The
                `compact_20260112` strategy requires a supported model. Its `input_tokens`
                trigger value must be at least 50,000 when provided; see
                [Anthropic's compaction documentation](https://platform.claude.com/docs/en/build-with-claude/compaction).
            betas: Anthropic beta identifiers.
            container: Container identifier, or an object with optional ``id`` and ``skills``.
                A string reuses an existing container. An object selects Skills for a fresh
                container or reuses one while attaching Skills. See
                [Anthropic's Skills container parameter](https://platform.claude.com/docs/en/build-with-claude/skills-guide#container-parameter).
            inference_geo: Anthropic's region to run the request in, such as ``us``. When omitted,
                Anthropic uses the workspace's ``default_inference_geo``. The response reports where
                the request ran in ``usage.inference_geo``. Providers without a matching option raise
                `UnsupportedParameterError`.
            output_format: Structured output, mirroring Anthropic's ``messages.parse``/
                ``output_config``. Either a Pydantic ``BaseModel``/dataclass **type** (typed
                ``parsed_output``) or a raw Anthropic ``output_config`` **dict** for non-Pydantic
                JSON schemas (``parsed_output`` holds the parsed JSON). Non-streaming calls return
                Anthropic's ``ParsedMessage`` for types or mappings with a non-empty schema dict;
                mappings without one return ``MessageResponse``. A mapping can be streamed, as
                schema-constrained JSON text; a type streams only on providers with native support.
                Native Anthropic typed beta requests return ``ParsedBetaMessage`` when
                ``context_management`` is set or beta identifiers are supplied.
            timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
                An explicit ``None`` is treated the same as omitting it (the provider's default
                applies), so it cannot request an unbounded timeout. Providers that have no
                per-request timeout raise `UnsupportedParameterError`; set a timeout on their
                client via `client_args` instead.
            **kwargs: Additional provider-specific arguments.

        Returns:
            MessageResponse, or ParsedMessage for a typed or schema-backed `output_format`.
            Native Anthropic typed beta requests return ParsedBetaMessage instead.
            Streaming calls return an async iterator of MessageStreamEvent.

        Raises:
            UnsupportedParameterError: If `inference_geo` is used with a provider that has no
                matching option.
            ValueError: If an `output_format` type is combined with `stream=True` for a provider
                that does not support streaming typed structured output.
            NotImplementedError: If `container`, `context_management`, or `betas` is used
                with a provider that has no native Anthropic Messages API.

        """
        # A raw output_config dict streams as JSON text deltas, as Anthropic's own API does, and
        # the bridge streams its schema as a `response_format`. Only a type needs a finished
        # message to parse into, which a stream never produces.
        if (
            is_structured_output_type(output_format)
            and stream
            and not self.SUPPORTS_MESSAGES_STRUCTURED_OUTPUT_STREAMING
        ):
            msg = "stream is not supported for output_format"
            raise ValueError(msg)

        from any_llm.utils.messages_compat import without_bridged_thinking_signatures

        params = MessagesParams(
            model=model,
            messages=without_bridged_thinking_signatures(messages),
            max_tokens=max_tokens,
            system=system,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stream=stream,
            stop_sequences=stop_sequences,
            tools=tools,
            tool_choice=tool_choice,
            metadata=metadata,
            thinking=thinking,
            cache_control=cache_control,
            prompt_cache_key=prompt_cache_key,
            service_tier=service_tier,
            safeguards=safeguards,
            context_management=context_management,
            betas=betas,
            container=container,
            inference_geo=inference_geo,
            output_format=output_format,
        )
        self._validate_prompt_cache_key(prompt_cache_key)
        if inference_geo is not None and not self.SUPPORTS_MESSAGES_INFERENCE_GEO:
            parameter_name = "inference_geo"
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)
        # The bridged path forwards these kwargs to _acompletion, so route timeout through the same
        # capability check the completion API uses rather than letting it reach the provider SDK raw.
        self._validate_and_forward_timeout(timeout, kwargs)
        result = await self._amessages(params, **kwargs)

        # The Anthropic provider already returns a ParsedMessage via native messages.parse (typed
        # case); for the raw-dict case and for all bridged providers it returns a MessageResponse,
        # so build the same ParsedMessage shape from the response's JSON text here.
        if output_format is not None and isinstance(result, MessageResponse):
            if isinstance(output_format, dict):
                format_config = normalize_output_config(output_format).get("format")
                schema = format_config.get("schema") if isinstance(format_config, dict) else None
                if not isinstance(schema, dict) or not schema:
                    return result
            return build_parsed_message(result, output_format)

        return result

    async def _amessages(
        self, params: MessagesParams, **kwargs: Any
    ) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
        """Default implementation: converts Messages ↔ Completions format.

        Providers with native Messages API support (e.g., Anthropic) override this
        for direct pass-through.
        """
        if params.container is not None:
            msg = "container requires a provider with a native Anthropic Messages API"
            raise NotImplementedError(msg)
        if params.safeguards is not None or params.context_management is not None or params.betas:
            msg = "safeguards, context_management and betas require a provider with a native Anthropic Messages API"
            raise NotImplementedError(msg)

        from any_llm.types.completion import CompletionParams
        from any_llm.utils.messages_compat import (
            StreamingState,
            chat_completion_chunk_to_message_stream_events,
            chat_completion_to_message_response,
            close_open_blocks,
            messages_params_to_completion_params,
            split_cached_input_tokens,
        )

        completion_kwargs = messages_params_to_completion_params(
            params, cache_breakpoints=self._READS_CACHE_CONTROL_SIDE_CHANNEL
        )
        completion_params = CompletionParams(**completion_kwargs)
        completion_params.reasoning_effort = self._reasoning_effort_for_model(
            completion_params.reasoning_effort, completion_params.model_id
        )
        try:
            result = await self._acompletion(completion_params, **kwargs)
        except UnsupportedParameterError as exc:
            # parallel_tool_calls is synthesized here from Anthropic's tool_choice, so a
            # provider that rejects it would otherwise name a parameter the caller never sent.
            if exc.parameter_name != "parallel_tool_calls" or "parallel_tool_calls" not in completion_kwargs:
                raise
            msg = "tool_choice.disable_parallel_tool_use"
            raise UnsupportedParameterError(msg, self.PROVIDER_NAME) from exc

        if isinstance(result, ChatCompletion):
            return chat_completion_to_message_response(result)

        async def convert_stream() -> AsyncIterator[MessageStreamEvent]:
            state = StreamingState()

            def usage_delta(stop_reason: StopReason | None) -> MessageDeltaEvent:
                input_tokens, cache_read = split_cached_input_tokens(
                    state.input_tokens,
                    state.cache_read_input_tokens,
                    state.cache_creation_input_tokens,
                )
                return MessageDeltaEvent(
                    type="message_delta",
                    delta=MessageDelta(stop_reason=stop_reason),
                    usage=MessageDeltaUsage(
                        output_tokens=state.output_tokens,
                        input_tokens=input_tokens,
                        cache_read_input_tokens=cache_read,
                        cache_creation_input_tokens=state.cache_creation_input_tokens,
                    ),
                )

            try:
                async for chunk in result:
                    for event in chat_completion_chunk_to_message_stream_events(chunk, state):
                        yield event
            except Exception:
                # Flush the usage accumulated so far before re-raising, so a mid-stream failure still reports tokens.
                # Report stop_reason=None so a finish_reason seen before the failure is never mistaken for a
                # successful completion; message_stop stays reserved for the clean-completion path below.
                if state.started:
                    yield usage_delta(None)
                raise
            finally:
                await aclose_quietly(result)

            if state.started and not state.finished:
                # Without a finish_reason a complete message cannot be told from a cut one, so end it
                # like the failure path above: usage, but no stop_reason and no message_stop.
                yield usage_delta(None)
                return

            # Emit the closing events after the full stream is consumed so trailing-chunk usage is included.
            if state.started:
                for close_event in close_open_blocks(state):
                    yield close_event
                yield usage_delta(state.stop_reason or "end_turn")
                yield MessageStopEvent(type="message_stop")

        return convert_stream()

    # Overloads let type checkers narrow the return type based on response_format and stream.
    @overload
    def responses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        response_format: type[ResponseFormatT],
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ParsedResponse[ResponseFormatT]: ...

    @overload
    def responses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        stream: Literal[True],
        **kwargs: Any,
    ) -> Iterator[ResponseStreamEvent]: ...

    @overload
    def responses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        response_format: dict[str, Any] | None = ...,
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ResponseResource | Response: ...

    @overload
    def responses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        response_format: dict[str, Any] | type | None = ...,
        stream: bool | None = ...,
        **kwargs: Any,
    ) -> ResponseResource | Response | Iterator[ResponseStreamEvent] | ParsedResponse[Any]: ...

    def responses(
        self, model: str, input_data: ResponseInput, **kwargs: Any
    ) -> ResponseResource | Response | Iterator[ResponseStreamEvent] | ParsedResponse[Any]:
        """Create a response synchronously.

        See [AnyLLM.aresponses][any_llm.any_llm.AnyLLM.aresponses]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        if kwargs.get("stream"):
            return async_coro_to_sync_iter(
                cast(
                    "Coroutine[Any, Any, AsyncIterator[ResponseStreamEvent]]",
                    self.aresponses(model, input_data, **kwargs),
                ),
                allow_running_loop=allow_running_loop,
            )

        response = run_async_in_sync(
            self.aresponses(model, input_data, **kwargs), allow_running_loop=allow_running_loop
        )
        # ParsedResponse (structured output) is a subclass of Response, so it is covered here.
        if isinstance(response, (ResponseResource, Response)):
            return response
        return async_iter_to_sync_iter(response, allow_running_loop=allow_running_loop)

    # Overloads let type checkers narrow the return type based on response_format and stream.
    @overload
    async def aresponses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        response_format: type[ResponseFormatT],
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ParsedResponse[ResponseFormatT]: ...

    @overload
    async def aresponses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        stream: Literal[True],
        **kwargs: Any,
    ) -> AsyncIterator[ResponseStreamEvent]: ...

    @overload
    async def aresponses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        response_format: dict[str, Any] | None = ...,
        stream: Literal[False] | None = ...,
        **kwargs: Any,
    ) -> ResponseResource | Response: ...

    @overload
    async def aresponses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        response_format: dict[str, Any] | type | None = ...,
        stream: bool | None = ...,
        **kwargs: Any,
    ) -> ResponseResource | Response | AsyncIterator[ResponseStreamEvent] | ParsedResponse[Any]: ...

    @handle_exceptions(wrap_streaming=True)
    async def aresponses(
        self,
        model: str,
        input_data: ResponseInput,
        *,
        tools: list[dict[str, Any] | Callable[..., Any]] | Any | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stream: bool | None = None,
        instructions: str | None = None,
        max_tool_calls: int | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning: Any | None = None,
        text: Any | None = None,
        response_format: dict[str, Any] | type | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        truncation: str | None = None,
        context_management: list[dict[str, Any]] | None = None,
        store: bool | None = None,
        service_tier: str | None = None,
        user: str | None = None,
        metadata: dict[str, str] | None = None,
        previous_response_id: str | None = None,
        include: list[str] | None = None,
        background: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_key: str | None = None,
        prompt_cache_retention: str | None = None,
        conversation: str | dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109  # forwarded to the provider SDK, which owns the timeout
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ResponseResource | Response | AsyncIterator[ResponseStreamEvent] | ParsedResponse[Any]:
        """Create a response using the OpenResponses API.

        This implements the OpenResponses specification and returns either
        `openresponses_types.ResponseResource` (for OpenResponses-compliant providers)
        or `openai.types.responses.Response` (for providers using OpenAI's native API, including `openai`).
        If `stream=True`, an iterator of streaming event dicts is returned.

        Args:
            model: Model identifier for the chosen provider (e.g., model='gpt-4.1-mini' for LLMProvider.OPENAI).
            input_data: Input text or a list of wire-format Responses items.
                Items are passed through unchanged so prior response output and
                reasoning items can be replayed in a stateless conversation.
            tools: Optional tools for tool calling (Python callables or OpenAI tool dicts)
            tool_choice: Controls which tools the model can call
            max_output_tokens: Maximum number of output tokens to generate
            temperature: Controls randomness in the response (0.0 to 2.0)
            top_p: Controls diversity via nucleus sampling (0.0 to 1.0)
            stream: Whether to stream response events
            instructions: A system (or developer) message inserted into the model's context.
            max_tool_calls: The maximum number of total calls to built-in tools that can be processed in a response. This maximum number applies across all built-in tool calls, not per individual tool. Any further attempts to call a tool by the model will be ignored.
            parallel_tool_calls: Whether to allow the model to run tool calls in parallel.
            reasoning: Configuration options for reasoning models.
            text: Configuration options for a text response from the model. Can be plain text or structured JSON data.
            response_format: Structured-output type. When a Pydantic ``BaseModel`` or dataclass is passed, the
                response is parsed and returned as a ``ParsedResponse`` whose ``output_parsed`` holds the typed
                object (the Responses-API analogue of ``client.responses.parse``). A raw OpenAI ``text.format``
                dict is also accepted and passed through unparsed.
            presence_penalty: Penalizes new tokens based on whether they appear in the text so far.
            frequency_penalty: Penalizes new tokens based on their frequency in the text so far.
            truncation: Controls how the service truncates input when it exceeds the model context window.
            context_management: OpenAI Responses context management configuration. Use a
                `compaction` entry with `compact_threshold` to enable server-side compaction;
                see [OpenAI's compaction documentation](https://platform.openai.com/docs/guides/compaction).
            store: Whether to store the response so it can be retrieved later.
            service_tier: The service tier to use for this request.
            user: A unique identifier representing your end user.
            metadata: Key-value pairs for custom metadata (up to 16 pairs).
            previous_response_id: The ID of the response to use as the prior turn for this request.
            include: Items to include in the response (e.g., 'reasoning.encrypted_content').
            background: Whether to run the request in the background and return immediately.
            safety_identifier: A stable identifier used for safety monitoring and abuse detection.
            prompt_cache_key: A key to use when reading from or writing to the prompt cache.
            prompt_cache_retention: How long to retain a prompt cache entry created by this request.
            conversation: The conversation to associate this response with (ID string or ConversationParam object).
            timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
                An explicit ``None`` is treated the same as omitting it (the provider's default
                applies), so it cannot request an unbounded timeout. Providers that have no
                per-request timeout raise `UnsupportedParameterError`; set a timeout on their
                client via `client_args` instead.
            extra_body: Additional fields to merge into an OpenAI-compatible Responses request body.
            **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

        Returns:
            Either a `ResponseResource` object (OpenResponses-compliant providers),
            a `Response` object (OpenAI's native API, including `openai`), a `ParsedResponse` (when a
            structured `response_format` type is given), or an iterator of
            `ResponseStreamEvent` (streaming).

        Raises:
            NotImplementedError: If the selected provider does not support the Responses API.
            ValueError: If a structured `response_format` is combined with `stream=True`.

        """
        if is_structured_output_type(response_format) and stream:
            msg = "stream is not supported for response_format"
            raise ValueError(msg)

        prepared_tools = None
        if tools:
            prepared_tools = [
                _flatten_responses_tool(tool) for tool in prepare_tools(tools, built_in_tools=self.BUILT_IN_TOOLS)
            ]

        provider_kwargs: dict[str, Any] = {
            name: kwargs.pop(name) for name in ("extra_headers", "extra_query") if name in kwargs
        }
        params = ResponsesParams(
            model=model,
            input=cast("ResponseInputPayload", input_data),
            tools=prepared_tools,
            tool_choice=tool_choice,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream,
            instructions=instructions,
            max_tool_calls=max_tool_calls,
            parallel_tool_calls=parallel_tool_calls,
            reasoning=reasoning,
            text=text,
            response_format=response_format,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            truncation=truncation,
            context_management=context_management,
            store=store,
            service_tier=service_tier,
            user=user,
            metadata=metadata,
            previous_response_id=previous_response_id,
            include=include,
            background=background,
            safety_identifier=safety_identifier,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_retention=prompt_cache_retention,
            conversation=conversation,
            **kwargs,
        )

        self._validate_and_forward_timeout(timeout, provider_kwargs)
        if extra_body is not None:
            provider_kwargs["extra_body"] = extra_body
        result = await self._aresponses(params, **provider_kwargs)

        if is_structured_output_type(response_format):
            # OpenAI-SDK providers return a ParsedResponse directly (via responses.parse);
            # other providers return a raw Response/ResponseResource that we parse here.
            if isinstance(result, ParsedResponse):
                return result
            if isinstance(result, (Response, ResponseResource)):
                parsed = parse_responses_output(result, response_format)
                if parsed is not None:
                    return parsed

        return result

    async def _aresponses(
        self, params: ResponsesParams, **kwargs: Any
    ) -> ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]:
        if not self.SUPPORTS_RESPONSES:
            msg = "Provider doesn't support responses."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _aresponses method"
        raise NotImplementedError(msg)

    def _embedding(self, model: str, inputs: str | list[str], **kwargs: Any) -> CreateEmbeddingResponse:
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.aembedding(model, inputs, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def aembedding(self, model: str, inputs: EmbeddingInputs, **kwargs: Any) -> CreateEmbeddingResponse:
        check_embedding_inputs(self, inputs)
        # Providers that accept content parts widen their own `_aembedding` signature.
        return await self._aembedding(model, cast("str | list[str]", inputs), **kwargs)

    async def _aembedding(self, model: str, inputs: str | list[str], **kwargs: Any) -> CreateEmbeddingResponse:
        if not self.SUPPORTS_EMBEDDING:
            msg = "Provider doesn't support embedding."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _aembedding method"
        raise NotImplementedError(msg)

    def _image_generation(self, model: str, prompt: str, **kwargs: Any) -> ImagesResponse:
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.aimage_generation(model, prompt, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def aimage_generation(
        self,
        model: str,
        prompt: str,
        *,
        n: int | None = None,
        size: str | None = None,
        quality: str | None = None,
        style: str | None = None,
        response_format: Literal["url", "b64_json"] | None = None,
        user: str | None = None,
        **kwargs: Any,
    ) -> ImagesResponse:
        """Create an image asynchronously.

        Args:
            model: Model identifier for the chosen provider (e.g., model='dall-e-3' for LLMProvider.OPENAI).
            prompt: A text description of the desired image(s).
            n: Number of images to generate.
            size: Size of the generated images (e.g., '1024x1024').
            quality: Quality of the generated images (e.g., 'standard', 'hd', 'low', 'high').
            style: Style of the generated images ('vivid' or 'natural').
            response_format: Format of the generated images ('url' or 'b64_json').
            user: Unique identifier for the end user.
            **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

        Returns:
            The image generation response from the provider.

        """
        if not self.SUPPORTS_IMAGE_GENERATION:
            msg = "Provider doesn't support image generation."
            raise NotImplementedError(msg)
        params = ImageGenerationParams(
            model_id=model,
            prompt=prompt,
            n=n,
            size=size,
            quality=quality,
            style=style,
            response_format=response_format,
            user=user,
        )
        return await self._aimage_generation(params, **kwargs)

    async def _aimage_generation(self, params: ImageGenerationParams, **kwargs: Any) -> ImagesResponse:
        msg = "Subclasses must implement _aimage_generation method"
        raise NotImplementedError(msg)

    def _image_edit(self, model: str, image: ImageInput, prompt: str, **kwargs: Any) -> ImagesResponse:
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(
            self.aimage_edit(model, image, prompt, **kwargs), allow_running_loop=allow_running_loop
        )

    @handle_exceptions()
    async def aimage_edit(
        self,
        model: str,
        image: ImageInput,
        prompt: str,
        *,
        n: int | None = None,
        size: str | None = None,
        quality: str | None = None,
        response_format: Literal["url", "b64_json"] | None = None,
        user: str | None = None,
        **kwargs: Any,
    ) -> ImagesResponse:
        """Edit or extend one or more images asynchronously.

        Args:
            model: Model identifier for the chosen provider (e.g., model='gpt-image-1' for LLMProvider.OPENAI).
            image: The image to edit, or a list of images. Each is bytes, a path, a readable binary
                file object, or a ``(filename, content, content_type)`` tuple. PNG, JPEG and WEBP
                bytes are uploaded under their content type.
            prompt: A text description of the desired image(s).
            n: Number of images to generate.
            size: Size of the generated images (e.g., '1024x1024').
            quality: Quality of the generated images (e.g., 'low', 'medium', 'high').
            response_format: Format of the generated images ('url' or 'b64_json').
            user: Unique identifier for the end user.
            **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

        Returns:
            The image edit response from the provider.

        """
        if not self.SUPPORTS_IMAGE_EDIT:
            msg = "Provider doesn't support image edit."
            raise NotImplementedError(msg)
        params = ImageEditParams(
            model_id=model,
            image=image,
            prompt=prompt,
            n=n,
            size=size,
            quality=quality,
            response_format=response_format,
            user=user,
        )
        return await self._aimage_edit(params, **kwargs)

    async def _aimage_edit(self, params: ImageEditParams, **kwargs: Any) -> ImagesResponse:
        msg = "Subclasses must implement _aimage_edit method"
        raise NotImplementedError(msg)

    def _transcription(self, model: str, file: AudioInput, **kwargs: Any) -> Transcription:
        """Transcribe audio synchronously.

        See [AnyLLM.atranscription][any_llm.any_llm.AnyLLM.atranscription]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.atranscription(model, file, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def atranscription(
        self,
        model: str,
        file: AudioInput,
        *,
        filename: str | None = None,
        mime_type: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        response_format: Literal["json", "text", "srt", "verbose_json", "vtt"] | None = None,
        temperature: float | None = None,
        timestamp_granularities: list[Literal["word", "segment"]] | None = None,
        **kwargs: Any,
    ) -> Transcription:
        """Transcribe audio asynchronously.

        Args:
            model: Model identifier for the chosen provider (e.g., model='whisper-1' for LLMProvider.OPENAI).
            file: Audio to transcribe: bytes, a readable binary file object, or a path.
                Supported formats: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm.
            filename: Name to upload the audio under. See [atranscription][any_llm.api.atranscription].
            mime_type: Content type to upload the audio under.
            language: The language of the input audio in ISO-639-1 format.
            prompt: Optional text to guide the model's style or continue a previous segment.
            response_format: Output format: 'json', 'text', 'srt', 'verbose_json', or 'vtt'.
            temperature: Sampling temperature, between 0 and 1.
            timestamp_granularities: Timestamp granularities ('word' and/or 'segment').
            **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

        Returns:
            The transcription response from the provider.

        """
        if not self.SUPPORTS_AUDIO_TRANSCRIPTION:
            msg = "Provider doesn't support audio transcription."
            raise NotImplementedError(msg)
        params = AudioTranscriptionParams(
            model_id=model,
            file=file,
            filename=filename,
            mime_type=mime_type,
            language=language,
            prompt=prompt,
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
        )
        return await self._atranscription(params, **kwargs)

    async def _atranscription(self, params: AudioTranscriptionParams, **kwargs: Any) -> Transcription:
        msg = "Subclasses must implement _atranscription method"
        raise NotImplementedError(msg)

    def _speech(
        self,
        model: str,
        input: str,  # noqa: A002
        voice: str,
        **kwargs: Any,
    ) -> bytes:
        """Generate speech from text synchronously.

        See [AnyLLM.aspeech][any_llm.any_llm.AnyLLM.aspeech]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.aspeech(model, input, voice, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def aspeech(
        self,
        model: str,
        input: str,  # noqa: A002
        voice: str,
        *,
        instructions: str | None = None,
        response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] | None = None,
        speed: float | None = None,
        **kwargs: Any,
    ) -> bytes:
        """Generate speech from text asynchronously.

        Args:
            model: Model identifier for the chosen provider (e.g., model='tts-1' for LLMProvider.OPENAI).
            input: The text to generate audio for. Maximum 4096 characters.
            voice: The voice to use for generation (e.g., 'alloy', 'echo', 'shimmer').
            instructions: Additional voice instructions (not supported by all models).
            response_format: Output audio format: 'mp3', 'opus', 'aac', 'flac', 'wav', or 'pcm'.
            speed: Speed of the generated audio (0.25 to 4.0). Default 1.0.
            **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

        Returns:
            The generated audio content as bytes.

        """
        if not self.SUPPORTS_AUDIO_SPEECH:
            msg = "Provider doesn't support audio speech."
            raise NotImplementedError(msg)
        params = AudioSpeechParams(
            model_id=model,
            input=input,
            voice=voice,
            instructions=instructions,
            response_format=response_format,
            speed=speed,
        )
        return await self._aspeech(params, **kwargs)

    async def _aspeech(self, params: AudioSpeechParams, **kwargs: Any) -> bytes:
        msg = "Subclasses must implement _aspeech method"
        raise NotImplementedError(msg)

    def _moderation(
        self,
        model: str,
        input: str | list[str] | list[dict[str, Any]],  # noqa: A002
        **kwargs: Any,
    ) -> ModerationResponse:
        """Run a moderation check synchronously.

        See [AnyLLM.amoderation][any_llm.any_llm.AnyLLM.amoderation]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(
            self.amoderation(model, input, **kwargs),
            allow_running_loop=allow_running_loop,
        )

    @handle_exceptions()
    async def amoderation(
        self,
        model: str,
        input: str | list[str] | list[dict[str, Any]],  # noqa: A002
        **kwargs: Any,
    ) -> ModerationResponse:
        """Run a moderation check asynchronously.

        Args:
            model: Provider-specific moderation model identifier.
            input: A string, list of strings, or list of OpenAI-style content-part
                dicts (for multimodal moderation).
            **kwargs: Additional provider-specific arguments. Pass
                ``include_raw=True`` to populate ``ModerationResult.provider_raw``.

        Returns:
            A ModerationResponse with one ``ModerationResult`` per input item.

        Raises:
            NotImplementedError: If the provider does not support moderation.
        """
        return await self._amoderation(model, input, **kwargs)

    async def _amoderation(
        self,
        model: str,
        input: str | list[str] | list[dict[str, Any]],  # noqa: A002
        **kwargs: Any,
    ) -> ModerationResponse:
        if not self.SUPPORTS_MODERATION:
            msg = f"Provider {self.PROVIDER_NAME} does not support moderation"
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _amoderation method"
        raise NotImplementedError(msg)

    def _rerank(self, model: str, query: str, documents: list[str], **kwargs: Any) -> RerankResponse:
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.arerank(model, query, documents, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def arerank(self, model: str, query: str, documents: list[str], **kwargs: Any) -> RerankResponse:
        """Rerank documents by relevance to a query.

        Args:
            model: Model identifier for the rerank model.
            query: The search query string.
            documents: List of document strings to rerank.
            **kwargs: Additional provider-specific arguments.

        Returns:
            RerankResponse with results sorted by relevance_score descending.

        Raises:
            NotImplementedError: If the provider does not support reranking.

        """
        response = await self._arerank(model, query, documents, **kwargs)
        if not response.model:
            response.model = model
        return response

    async def _arerank(self, model: str, query: str, documents: list[str], **kwargs: Any) -> RerankResponse:
        if not self.SUPPORTS_RERANK:
            msg = "Provider doesn't support rerank."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _arerank method"
        raise NotImplementedError(msg)

    def decide(
        self,
        model: str,
        state: JSONContent,
        questions: QuestionsInput,
        *,
        images: list[str] | None = None,
        **kwargs: Any,
    ) -> DecideResponse:
        """Answer named questions about a state synchronously.

        See [AnyLLM.adecide][any_llm.any_llm.AnyLLM.adecide]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(
            self.adecide(model, state, questions, images=images, **kwargs), allow_running_loop=allow_running_loop
        )

    @handle_exceptions()
    async def adecide(
        self,
        model: str,
        state: JSONContent,
        questions: QuestionsInput,
        *,
        images: list[str] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109  # forwarded to the provider SDK, which owns the timeout
        **kwargs: Any,
    ) -> DecideResponse:
        """Answer named yes/no, choice, and score questions about a state.

        Args:
            model: Model identifier.
            state: Text, a JSON object, or an array the questions refer to.
            questions: Names mapped to `Noul`, `Choice` or `Score` questions, their dict forms, or
                objects with the same attributes. The response uses the same names to key the answers.
            images: Images the questions refer to, as data URLs (`data:image/...;base64,...`).
                Providers that do not accept images (`SUPPORTS_DECIDE_IMAGE`) raise
                `UnsupportedParameterError`.
            timeout: Per-request timeout in seconds. Providers that have no per-request timeout
                raise `UnsupportedParameterError`.
            **kwargs: Additional provider-specific arguments.

        Returns:
            DecideResponse with one answer per question.

        Raises:
            NotImplementedError: If the provider does not support decide. Raised as is, with or
                without unified exceptions.
            pydantic.ValidationError: If `questions` is not a mapping of valid questions. Raised
                before anything is sent, with or without unified exceptions.

        """
        if not self.SUPPORTS_DECIDE:
            # Checked before the parameters, so an unsupported provider is reported as such rather
            # than as a timeout problem.
            msg = "Provider doesn't support decide."
            raise NotImplementedError(msg)
        if images is not None:
            if not self.SUPPORTS_DECIDE_IMAGE:
                parameter_name = "images"
                raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)
            kwargs["images"] = images
        self._validate_and_forward_timeout(timeout, kwargs)
        # from_attributes accepts question objects of the same shape, such as the typesafe_sdk classes.
        validated = _QUESTIONS_ADAPTER.validate_python(questions, from_attributes=True)
        response = await self._adecide(model, state, validated, **kwargs)
        if not response.model:
            response.model = model
        return response

    async def _adecide(
        self, model: str, state: JSONContent, questions: dict[str, Question], **kwargs: Any
    ) -> DecideResponse:
        if not self.SUPPORTS_DECIDE:
            msg = "Provider doesn't support decide."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _adecide method"
        raise NotImplementedError(msg)

    def list_models(self, **kwargs: Any) -> Sequence[Model]:
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.alist_models(**kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def alist_models(self, **kwargs: Any) -> Sequence[Model]:
        return await self._alist_models(**kwargs)

    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        if not self.SUPPORTS_LIST_MODELS:
            msg = "Provider doesn't support listing models."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _alist_models method"
        raise NotImplementedError(msg)

    def create_batch(self, **kwargs: Any) -> Batch:
        """Create a batch synchronously.

        See [AnyLLM.acreate_batch][any_llm.any_llm.AnyLLM.acreate_batch]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.acreate_batch(**kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        """Create a batch job asynchronously.

        Args:
            input_file_path: Path to a local file containing batch requests in JSONL format.
            endpoint: The endpoint to be used for all requests (e.g., '/v1/chat/completions')
            completion_window: The time frame within which the batch should be processed (default: '24h')
            metadata: Optional custom metadata for the batch
            **kwargs: Additional provider-specific arguments

        Returns:
            The created batch object

        """
        return await self._acreate_batch(
            input_file_path=input_file_path,
            endpoint=endpoint,
            completion_window=completion_window,
            metadata=metadata,
            **kwargs,
        )

    async def _acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        if not self.SUPPORTS_BATCH:
            msg = "Provider doesn't support batch completions."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _acreate_batch method"
        raise NotImplementedError(msg)

    def retrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch synchronously.

        See [AnyLLM.aretrieve_batch][any_llm.any_llm.AnyLLM.aretrieve_batch]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.aretrieve_batch(batch_id, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch job asynchronously.

        Args:
            batch_id: The ID of the batch to retrieve
            **kwargs: Additional provider-specific arguments

        Returns:
            The batch object

        """
        return await self._aretrieve_batch(batch_id, **kwargs)

    async def _aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        if not self.SUPPORTS_BATCH:
            msg = "Provider doesn't support batch completions."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _aretrieve_batch method"
        raise NotImplementedError(msg)

    def cancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Cancel a batch synchronously.

        See [AnyLLM.acancel_batch][any_llm.any_llm.AnyLLM.acancel_batch]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.acancel_batch(batch_id, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Cancel a batch job asynchronously.

        Args:
            batch_id: The ID of the batch to cancel
            **kwargs: Additional provider-specific arguments

        Returns:
            The cancelled batch object

        """
        return await self._acancel_batch(batch_id, **kwargs)

    async def _acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        if not self.SUPPORTS_BATCH:
            msg = "Provider doesn't support batch completions."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _acancel_batch method"
        raise NotImplementedError(msg)

    def list_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batches synchronously.

        See [AnyLLM.alist_batches][any_llm.any_llm.AnyLLM.alist_batches]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(
            self.alist_batches(after=after, limit=limit, **kwargs), allow_running_loop=allow_running_loop
        )

    @handle_exceptions()
    async def alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batch jobs asynchronously.

        Args:
            after: A cursor for pagination. Returns batches after this batch ID.
            limit: Maximum number of batches to return. When omitted, the provider's own default applies.
            **kwargs: Additional provider-specific arguments

        Returns:
            A list of batch objects

        """
        return await self._alist_batches(after=after, limit=limit, **kwargs)

    async def _alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        if not self.SUPPORTS_BATCH:
            msg = "Provider doesn't support batch completions."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _alist_batches method"
        raise NotImplementedError(msg)

    def retrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve batch results synchronously.

        See [AnyLLM.aretrieve_batch_results][any_llm.any_llm.AnyLLM.aretrieve_batch_results]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(
            self.aretrieve_batch_results(batch_id, **kwargs),
            allow_running_loop=allow_running_loop,
        )

    @handle_exceptions()
    async def aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve the results of a completed batch job asynchronously.

        Args:
            batch_id: The ID of the batch to retrieve results for.
            **kwargs: Additional provider-specific arguments.

        Returns:
            The batch results containing per-request outcomes.

        Raises:
            BatchNotCompleteError: If the batch status is not 'completed'.

        """
        return await self._aretrieve_batch_results(batch_id, **kwargs)

    async def _aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        if not self.SUPPORTS_BATCH:
            msg = "Provider doesn't support batch completions."
            raise NotImplementedError(msg)
        msg = "Subclasses must implement _aretrieve_batch_results method"
        raise NotImplementedError(msg)

    def video_generation(self, model: str, prompt: str, **kwargs: Any) -> VideoJob:
        """Start a video generation job synchronously.

        See [AnyLLM.avideo_generation][any_llm.any_llm.AnyLLM.avideo_generation]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.avideo_generation(model, prompt, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def avideo_generation(
        self,
        model: str,
        prompt: str,
        *,
        seconds: int | None = None,
        size: str | None = None,
        resolution: str | None = None,
        aspect_ratio: str | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        reference_images: list[str] | None = None,
        reference_audios: list[str] | None = None,
        reference_videos: list[str] | None = None,
        first_frame: str | None = None,
        last_frame: str | None = None,
        generate_audio: bool | None = None,
        **kwargs: Any,
    ) -> VideoJob:
        """Start a video generation job asynchronously.

        Video generation is slow, so the provider returns a job rather than a video. Poll it
        with [AnyLLM.aretrieve_video][any_llm.any_llm.AnyLLM.aretrieve_video], or wait with
        [AnyLLM.apoll_video][any_llm.any_llm.AnyLLM.apoll_video], until `VideoJob.done`.

        Args:
            model: Model identifier for the chosen provider (e.g., 'ByteDance/Seedance-2.0' for Together).
            prompt: A text description of the desired video.
            seconds: Length of the video in seconds.
            size: Size of the video as ``WIDTHxHEIGHT`` (e.g., '1280x720'). Not combined with the next two.
            resolution: How sharp, by short side: '480p', '720p', '1080p' or '4k'.
            aspect_ratio: What shape, as ``WIDTH:HEIGHT`` (e.g., '16:9').
            seed: Seed for reproducible generation.
            negative_prompt: What the video should not contain.
            reference_images: Image URLs the video should take its subjects or style from.
            reference_audios: Audio URLs the video should follow, for lip sync, beat-matched motion or a sound track.
            reference_videos: Video URLs the video should take its motion, subjects or style from.
            first_frame: Image URL to start the video from.
            last_frame: Image URL to end the video on.
            generate_audio: Whether the video carries a sound track. None leaves the provider's default.
            **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

        Returns:
            The video job, usually still `queued` or `in_progress`.

        """
        if not self.SUPPORTS_VIDEO_GENERATION:
            msg = "Provider doesn't support video generation."
            raise NotImplementedError(msg)
        params = VideoGenerationParams(
            model_id=model,
            prompt=prompt,
            seconds=seconds,
            size=size,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            seed=seed,
            negative_prompt=negative_prompt,
            reference_images=reference_images,
            reference_audios=reference_audios,
            reference_videos=reference_videos,
            first_frame=first_frame,
            last_frame=last_frame,
            generate_audio=generate_audio,
        )
        return await self._avideo_generation(params, **kwargs)

    async def _avideo_generation(self, params: VideoGenerationParams, **kwargs: Any) -> VideoJob:
        msg = "Subclasses must implement _avideo_generation method"
        raise NotImplementedError(msg)

    def retrieve_video(self, video_id: str, **kwargs: Any) -> VideoJob:
        """Retrieve a video job synchronously.

        See [AnyLLM.aretrieve_video][any_llm.any_llm.AnyLLM.aretrieve_video]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.aretrieve_video(video_id, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def aretrieve_video(self, video_id: str, **kwargs: Any) -> VideoJob:
        """Retrieve a video job asynchronously.

        Args:
            video_id: The ID of the video job to retrieve.
            **kwargs: Additional provider-specific arguments.

        Returns:
            The video job with its current status, and its outputs once completed.

        """
        if not self.SUPPORTS_VIDEO_GENERATION:
            msg = "Provider doesn't support video generation."
            raise NotImplementedError(msg)
        return await self._aretrieve_video(video_id, **kwargs)

    async def _aretrieve_video(self, video_id: str, **kwargs: Any) -> VideoJob:
        msg = "Subclasses must implement _aretrieve_video method"
        raise NotImplementedError(msg)

    def complete_video_job(self, payload: dict[str, Any], *, model: str | None = None) -> VideoJob:
        """Finish a video job from the callback its provider posted to the caller's webhook.

        Some providers can deliver a video job to a webhook instead of holding the request open.
        The caller serves that webhook and passes the body it receives here. The finished job is
        returned, and ``retrieve_video`` reads it back in the same process. Nothing is sent to the
        provider, so there is no async twin.

        Args:
            payload: The JSON body the provider posted to the webhook.
            model: The model that rendered the job, for a callback that does not name it.

        Returns:
            The job the callback describes, usually `completed` or `failed`.

        """
        if not self.SUPPORTS_VIDEO_GENERATION:
            msg = "Provider doesn't support video generation."
            raise NotImplementedError(msg)
        return self._complete_video_job(payload, model=model)

    def _complete_video_job(self, payload: dict[str, Any], *, model: str | None) -> VideoJob:
        msg = "Provider does not deliver video jobs to a webhook."
        raise NotImplementedError(msg)

    def poll_video(
        self, video_id: str, *, poll_interval: float = 5.0, timeout: float | None = 600.0, **kwargs: Any
    ) -> VideoJob:
        """Wait for a video job to finish synchronously.

        See [AnyLLM.apoll_video][any_llm.any_llm.AnyLLM.apoll_video]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(
            self.apoll_video(video_id, poll_interval=poll_interval, timeout=timeout, **kwargs),
            allow_running_loop=allow_running_loop,
        )

    async def apoll_video(
        self,
        video_id: str,
        *,
        poll_interval: float = 5.0,
        timeout: float | None = 600.0,  # noqa: ASYNC109  # total wait across polls, not one request's timeout
        **kwargs: Any,
    ) -> VideoJob:
        """Retrieve a video job until it is `completed` or `failed`.

        Args:
            video_id: The ID of the video job to wait for.
            poll_interval: Seconds to wait between retrievals.
            timeout: Seconds to wait in total before giving up, or `None` to wait forever. The budget
                covers the retrievals and the waits between them, so a slow retrieval is cancelled
                once it runs out.
            **kwargs: Additional provider-specific arguments passed to each retrieval.

        Returns:
            The finished video job. A `failed` job is returned, not raised, so its `error` can be read.

        Raises:
            TimeoutError: If the job is still running after `timeout` seconds.

        """
        timeout_scope = asyncio.timeout(timeout)
        status: str = "unknown"
        try:
            async with timeout_scope:
                while True:
                    job = await self.aretrieve_video(video_id, **kwargs)
                    status = job.status
                    if job.done:
                        return job
                    await asyncio.sleep(poll_interval)
        except TimeoutError:
            if not timeout_scope.expired():
                # The provider raised a TimeoutError of its own; pass it through unchanged.
                raise
            msg = f"Video job {video_id} is still {status} after {timeout} seconds."
            raise TimeoutError(msg) from None

    def download_video(self, output: VideoOutput, **kwargs: Any) -> bytes:
        """Download a generated video synchronously.

        See [AnyLLM.adownload_video][any_llm.any_llm.AnyLLM.adownload_video]
        """
        allow_running_loop = kwargs.pop("allow_running_loop", INSIDE_NOTEBOOK)
        return run_async_in_sync(self.adownload_video(output, **kwargs), allow_running_loop=allow_running_loop)

    @handle_exceptions()
    async def adownload_video(self, output: VideoOutput, **kwargs: Any) -> bytes:
        """Return the bytes of a generated video.

        Inline data is decoded; a URL is fetched. Providers whose URLs need credentials
        override `_adownload_video`.

        Args:
            output: One entry of `VideoJob.outputs`.
            **kwargs: Additional provider-specific arguments.

        Returns:
            The video file, usually MP4.

        Raises:
            InvalidRequestError: If the output has neither data nor a URL.

        """
        if output.b64_data is not None:
            return base64.b64decode(output.b64_data)
        if output.url is None:
            msg = "Video output has neither a URL nor inline data to download."
            raise InvalidRequestError(msg)
        return await self._adownload_video(output.url, **kwargs)

    async def _adownload_video(self, url: str, **kwargs: Any) -> bytes:
        async with httpx.AsyncClient(follow_redirects=True, **kwargs) as client:
            response = await client.get(url)
            response.raise_for_status()
            return response.content
