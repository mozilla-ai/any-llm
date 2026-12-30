from collections.abc import Sequence
from typing import Any, Generic, Literal, TypeVar, cast

from openai.types import CreateEmbeddingResponse as OpenAICreateEmbeddingResponse
from openai.types.chat import ChatCompletionContentPartParam
from openai.types.chat.chat_completion import ChatCompletion as OpenAIChatCompletion
from openai.types.chat.chat_completion import Choice as OpenAIChoice
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk as OpenAIChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice as OpenAIChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta as OpenAIChoiceDelta
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall as OpenAIChoiceDeltaToolCall
from openai.types.chat.chat_completion_chunk import (
    ChoiceDeltaToolCallFunction as OpenAIChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_message import ChatCompletionMessage as OpenAIChatCompletionMessage
from openai.types.chat.chat_completion_message_custom_tool_call import (
    ChatCompletionMessageCustomToolCall as OpenAIChatCompletionMessageToolCall,
)
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall as OpenAIChatCompletionMessageFunctionToolCall,
)
from openai.types.chat.chat_completion_message_function_tool_call import Function as OpenAIFunction
from openai.types.completion_usage import CompletionTokensDetails as OpenAICompletionTokensDetails
from openai.types.completion_usage import CompletionUsage as OpenAICompletionUsage
from openai.types.completion_usage import PromptTokensDetails as OpenAIPromptTokensDetails
from openai.types.create_embedding_response import Usage as OpenAIUsage
from openai.types.embedding import Embedding as OpenAIEmbedding
from pydantic import (
    BaseModel,
    ConfigDict,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)
from typing_extensions import override


class CacheCreationTokenDetails(BaseModel):
    """Cache writes split by time-to-live, as Anthropic reports them."""

    ephemeral_5m_input_tokens: int | None = None
    ephemeral_1h_input_tokens: int | None = None


def _dump_foreign_model(model_cls: type[BaseModel], value: Any) -> Any:
    # A field typed as an any-llm subclass rejects instances of the OpenAI parent model.
    if isinstance(value, BaseModel) and not isinstance(value, model_cls):
        return value.model_dump()
    return value


class PromptTokensDetails(OpenAIPromptTokensDetails):
    """OpenAI prompt token breakdown extended with cache writes, their TTL split, and cached audio.

    As in OpenAI, ``cached_tokens`` and ``cache_write_tokens`` are subsets of ``prompt_tokens``.
    ``cached_audio_tokens`` is the part of ``cached_tokens`` that is audio, so it is a subset of
    ``audio_tokens`` too.
    """

    # Declared here because older openai-python releases do not define it on the parent model.
    cache_write_tokens: int | None = None
    cache_creation_token_details: CacheCreationTokenDetails | None = None
    cached_audio_tokens: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_openai_model(cls, value: Any) -> Any:
        return _dump_foreign_model(cls, value)


class CompletionTokensDetails(OpenAICompletionTokensDetails):
    """OpenAI completion token breakdown extended with image output tokens.

    Like ``audio_tokens`` and ``reasoning_tokens``, ``image_tokens`` is a subset of ``completion_tokens``.
    The name follows OpenAI's Images API usage (``output_tokens_details.image_tokens``).
    """

    image_tokens: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_openai_model(cls, value: Any) -> Any:
        return _dump_foreign_model(cls, value)


class ServerToolUsage(BaseModel):
    """Calls to tools the provider ran itself during the request, named as in Anthropic's usage."""

    web_search_requests: int | None = None
    """Web searches the provider ran, each one a query it sent to its search engine."""


class CompletionUsage(OpenAICompletionUsage):
    prompt_tokens_details: PromptTokensDetails | None = None
    completion_tokens_details: CompletionTokensDetails | None = None
    inference_geo: str | None = None
    """The region the request ran in, as Anthropic reports it (such as ``us`` or ``global``)."""
    server_tool_use: ServerToolUsage | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_openai_model(cls, value: Any) -> Any:
        return _dump_foreign_model(cls, value)

    # Unannotated on purpose: pydantic takes the serialization JSON schema from the return
    # annotation, and only an unannotated wrap serializer keeps the model's own field schema.
    @model_serializer(mode="wrap")
    def _omit_unreported_extensions(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
        """Keep the OpenAI usage shape for providers that report no region or server tool use."""
        data = handler(self)
        if isinstance(data, dict):
            if self.inference_geo is None:
                data.pop("inference_geo", None)
            if self.server_tool_use is None:
                data.pop("server_tool_use", None)
        return data


# See https://github.com/mozilla-ai/any-llm/issues/95:
# OpenAI Completion API doesn't include reasoning information, so we need to extend the openai type


class Reasoning(BaseModel):
    """Reasoning content emitted by a model.

    Serializes as a plain JSON string so that responses are compatible with
    OpenAI-style clients that expect ``delta.reasoning`` / ``message.reasoning``
    to be a string. The Python attribute ``content`` remains available for
    typed access (e.g. ``message.reasoning.content``).
    """

    content: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_input(cls, value: Any) -> Any:
        """Accept either a plain string or the ``{"content": str}`` object form."""
        if isinstance(value, str):
            return {"content": value}
        if isinstance(value, dict) and "content" in value and value["content"] is not None:
            return {"content": str(value["content"])}
        return value

    @model_serializer
    def _serialize(self) -> str:
        """Serialize as a plain string for OpenAI-compatible wire format."""
        return self.content


class ChatCompletionMessageFunctionToolCall(OpenAIChatCompletionMessageFunctionToolCall):
    """Extended tool call type that includes extra_content for provider-specific data.

    The extra_content field is used to store provider-specific metadata that needs
    to be preserved across multi-turn conversations. For example, Gemini 3 models
    require thought_signature to be passed back with function calls.

    Example extra_content structure for Gemini:
        {"google": {"thought_signature": "<base64-encoded-signature>"}}
    """

    extra_content: dict[str, Any] | None = None


ChatCompletionMessageToolCall = ChatCompletionMessageFunctionToolCall | OpenAIChatCompletionMessageToolCall


class ImageURL(BaseModel):
    """OpenAI-compatible URL for an image response part."""

    url: str


class ImageContent(BaseModel):
    """OpenAI-compatible image response content."""

    type: Literal["image_url"]
    image_url: ImageURL


class ChoiceDeltaAudio(BaseModel):
    """Partial audio object emitted by a streaming chat completion.

    Providers may send the identifier, transcript, data, and expiration timestamp in
    separate chunks, so every field is optional. The data field contains the
    base64-encoded bytes for the current chunk.
    """

    id: str | None = None
    data: str | None = None
    transcript: str | None = None
    expires_at: int | None = None


class ChatCompletionMessage(OpenAIChatCompletionMessage):
    tool_calls: list[ChatCompletionMessageToolCall] | None = None  # type: ignore[assignment]
    reasoning: Reasoning | None = None
    annotations: list[dict[str, Any]] | None = None  # type: ignore[assignment]
    extra_content: dict[str, Any] | None = None
    """Provider-specific metadata that needs to be preserved across multi-turn conversations.

    For example, Anthropic's extended thinking requires the encrypted ``signature`` of a
    ``thinking`` block to be passed back unmodified alongside subsequent tool calls.

    Example extra_content structure for Anthropic:
        {"anthropic": {"signature": "<encrypted-signature>"}}

    Anthropic server-tool invocations and results are available as raw ``content_blocks``.
    """

    images: list[ImageContent] | None = None


class _SdkRaw:
    """Hold a provider object so ``model_copy(deep=True)`` keeps the same one.

    The XML reasoning stream copies chunks with ``model_copy(deep=True)``. A plain private
    value would be duplicated. Returning this wrapper from ``__deepcopy__`` keeps one object.
    """

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __deepcopy__(self, _memo: dict[int, Any]) -> "_SdkRaw":
        return self


def _unwrap_raw(raw: Any) -> Any:
    if isinstance(raw, _SdkRaw):
        return raw.value
    return raw


def _private_without_raw(private: dict[str, Any] | None) -> dict[str, Any] | None:
    if not private or "_raw_response" not in private:
        return private
    kept = {key: value for key, value in private.items() if key != "_raw_response"}
    return kept or None


def _eq_ignoring_raw(model: BaseModel, other: object) -> bool:
    """Compare fields and extras, leaving out the private provider object.

    Pydantic includes ``__pydantic_private__`` in ``==``. Two completions with the same
    OpenAI-shaped fields stay equal when only that object differs. The original private
    dicts are put back even when comparison raises.
    """
    if not isinstance(other, BaseModel):
        # __eq__ must return NotImplemented so the other operand can try. The stubs type it as Any.
        return cast("bool", NotImplemented)
    saved_model = model.__pydantic_private__
    saved_other = other.__pydantic_private__
    model.__pydantic_private__ = _private_without_raw(saved_model)
    try:
        other.__pydantic_private__ = _private_without_raw(saved_other)
        try:
            return BaseModel.__eq__(model, other)
        finally:
            other.__pydantic_private__ = saved_other
    finally:
        model.__pydantic_private__ = saved_model


class Choice(OpenAIChoice):
    message: ChatCompletionMessage
    finish_reason: str  # type: ignore[assignment]


class ChatCompletion(OpenAIChatCompletion):
    choices: list[Choice]  # type: ignore[assignment]
    service_tier: str | None = None  # type: ignore[assignment]
    usage: CompletionUsage | None = None
    _raw_response: Any = PrivateAttr(default=None)

    @property
    def raw_response(self) -> Any:
        """Provider SDK object this completion was converted from.

        ``None`` when the provider is not wired to keep that object yet.
        """
        return _unwrap_raw(self._raw_response)

    @override
    def __eq__(self, other: object) -> bool:
        return _eq_ignoring_raw(self, other)

    # Equality ignores the provider object, and these models stay unhashable like other pydantic models.
    __hash__ = None  # type: ignore[assignment]


ContentType = TypeVar("ContentType")


class ParsedChatCompletionMessage(ChatCompletionMessage, Generic[ContentType]):
    parsed: ContentType | None = None


class ParsedChoice(Choice, Generic[ContentType]):
    message: ParsedChatCompletionMessage[ContentType]


class ParsedChatCompletion(ChatCompletion, Generic[ContentType]):
    choices: list[ParsedChoice[ContentType]]  # type: ignore[assignment]


class ChoiceDeltaToolCall(OpenAIChoiceDeltaToolCall):
    """Streaming counterpart of ``ChatCompletionMessageFunctionToolCall``.

    Adds the same ``extra_content`` field so provider-specific tool-call metadata (e.g.
    Gemini's ``thought_signature``) can be carried on streaming deltas, not just on the
    final non-streaming tool call.
    """

    extra_content: dict[str, Any] | None = None


class ChoiceDelta(OpenAIChoiceDelta):
    reasoning: Reasoning | None = None
    annotations: list[dict[str, Any]] | None = None
    tool_calls: list[ChoiceDeltaToolCall] | None = None  # type: ignore[assignment]
    extra_content: dict[str, Any] | None = None
    """Streaming counterpart of ``ChatCompletionMessage.extra_content``.

    Carries provider-specific metadata (e.g. Anthropic's thinking block ``signature``)
    that arrives as part of a streaming delta rather than the final message. Each finished
    Anthropic server-tool block arrives as a one-item ``content_blocks`` list.
    """

    images: list[ImageContent] | None = None
    audio: ChoiceDeltaAudio | None = None  # type: ignore[assignment]


class ChunkChoice(OpenAIChunkChoice):
    delta: ChoiceDelta
    finish_reason: str | None = None  # type: ignore[assignment]


class ChatCompletionChunk(OpenAIChatCompletionChunk):
    choices: list[ChunkChoice]  # type: ignore[assignment]
    service_tier: str | None = None  # type: ignore[assignment]
    usage: CompletionUsage | None = None
    _raw_response: Any = PrivateAttr(default=None)

    @property
    def raw_response(self) -> Any:
        """Provider SDK object this chunk was converted from.

        ``None`` when the provider is not wired to keep that object yet.
        """
        return _unwrap_raw(self._raw_response)

    @override
    def __eq__(self, other: object) -> bool:
        return _eq_ignoring_raw(self, other)

    __hash__ = None  # type: ignore[assignment]


def attach_raw_response(model: ChatCompletion | ChatCompletionChunk, raw: Any) -> None:
    """Remember the provider object. It stays out of ``model_dump``."""
    model._raw_response = _SdkRaw(raw)


def carry_raw_response(
    source: ChatCompletion | ChatCompletionChunk, dest: ChatCompletion | ChatCompletionChunk
) -> None:
    """Copy the private provider object onto a model rebuilt with ``model_validate``."""
    dest._raw_response = source._raw_response


Function = OpenAIFunction
CreateEmbeddingResponse = OpenAICreateEmbeddingResponse
Embedding = OpenAIEmbedding
EmbeddingInput = str | list[ChatCompletionContentPartParam]
"""One embedding input: a string, or a list of chat content parts (text, image_url, input_audio, file) fused into one vector."""
EmbeddingInputs = str | Sequence[EmbeddingInput]
Usage = OpenAIUsage
ChoiceDeltaToolCallFunction = OpenAIChoiceDeltaToolCallFunction

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "auto"]


class CompletionParams(BaseModel):
    """Normalized parameters for chat completions.

    This model is used internally to pass structured parameters from the public
    API layer to provider implementations, avoiding very long function
    signatures while keeping type safety.
    """

    model_config = ConfigDict(extra="forbid")

    model_id: str
    """Model identifier (e.g., 'mistral-small-latest')"""

    messages: list[dict[str, Any]]
    """List of messages for the conversation"""

    @field_validator("messages")
    def check_messages_not_empty(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:  # noqa: N805
        if not v:
            msg = "The `messages` list cannot be empty."
            raise ValueError(msg)
        return v

    tools: list[dict[str, Any] | Any] | None = None
    """List of tools for tool calling. Should be converted to OpenAI tool format dicts"""

    tool_choice: str | dict[str, Any] | None = None
    """Controls which tools the model can call"""

    temperature: float | None = None
    """Controls randomness in the response (0.0 to 2.0)"""

    top_p: float | None = None
    """Controls diversity via nucleus sampling (0.0 to 1.0)"""

    max_tokens: int | None = None
    """Maximum number of tokens to generate"""

    response_format: dict[str, Any] | type | None = None
    """Format specification for the response. Accepts Pydantic BaseModel subclasses, dataclass types, or dicts."""

    stream: bool | None = None
    """Whether to stream the response"""

    n: int | None = None
    """Number of completions to generate"""

    stop: str | list[str] | None = None
    """Stop sequences for generation"""

    presence_penalty: float | None = None
    """Penalize new tokens based on presence in text"""

    frequency_penalty: float | None = None
    """Penalize new tokens based on frequency in text"""

    seed: int | None = None
    """Random seed for reproducible results"""

    user: str | None = None
    """Unique identifier for the end user"""

    parallel_tool_calls: bool | None = None
    """Whether to allow parallel tool calls"""

    logprobs: bool | None = None
    """Include token-level log probabilities in the response"""

    top_logprobs: int | None = None
    """Number of top alternatives to return when logprobs are requested"""

    logit_bias: dict[str, float] | None = None
    """Bias the likelihood of specified tokens during generation"""

    stream_options: dict[str, Any] | None = None
    """Additional options controlling streaming behavior"""

    max_completion_tokens: int | None = None
    """Maximum number of tokens for the completion (provider-dependent)"""

    reasoning_effort: ReasoningEffort | None = "auto"
    """Reasoning effort level for models that support it. "auto" will map to each provider's default."""

    prompt_cache_key: str | None = None
    """A key to use when reading from or writing to a provider's prompt cache."""

    service_tier: str | None = None
    """The service tier to use for this request."""
