from typing import Annotated, Any, Literal

from anthropic.types import ContentBlock as AnthropicContentBlock
from anthropic.types import InputJSONDelta, RawContentBlockDelta, SignatureDelta, TextDelta, ThinkingDelta
from anthropic.types import Message as AnthropicMessage
from anthropic.types import MessageDeltaUsage as AnthropicMessageDeltaUsage
from anthropic.types import RawContentBlockDeltaEvent as AnthropicContentBlockDeltaEvent
from anthropic.types import RawContentBlockStartEvent as AnthropicContentBlockStartEvent
from anthropic.types import RawContentBlockStopEvent as AnthropicContentBlockStopEvent
from anthropic.types import RawMessageDeltaEvent as AnthropicMessageDeltaEvent
from anthropic.types import RawMessageStartEvent as AnthropicMessageStartEvent
from anthropic.types import RawMessageStopEvent as AnthropicMessageStopEvent
from anthropic.types import TextBlock as AnthropicTextBlock
from anthropic.types import ThinkingBlock as AnthropicThinkingBlock
from anthropic.types import ToolUseBlock as AnthropicToolUseBlock
from anthropic.types import Usage as AnthropicUsage
from anthropic.types.beta import (
    BetaAdvisorMessageIterationUsage,
    BetaCompactionBlock,
    BetaCompactionContentBlockDelta,
    BetaCompactionIterationUsage,
    BetaContainer,
    BetaContentBlock,
    BetaFallbackMessageIterationUsage,
    BetaMessageIterationUsage,
    BetaStopReason,
    BetaThinkingBlock,
)
from anthropic.types.beta.beta_context_management_response import BetaContextManagementResponse
from anthropic.types.beta.beta_diagnostics import BetaDiagnostics
from anthropic.types.beta.parsed_beta_message import ParsedBetaMessage, ParsedBetaTextBlock
from anthropic.types.parsed_message import ParsedMessage, ParsedTextBlock
from anthropic.types.raw_message_delta_event import Delta as AnthropicMessageDelta
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

__all__ = [
    "BetaContextManagementResponse",
    "BetaDiagnostics",
    "CompactionBlock",
    "CompactionDelta",
    "ContentBlock",
    "ContentBlockDeltaEvent",
    "ContentBlockStartEvent",
    "ContentBlockStopEvent",
    "InputJSONDelta",
    "IterationsUsage",
    "MessageContentBlock",
    "MessageDelta",
    "MessageDeltaEvent",
    "MessageDeltaUsage",
    "MessageIterationUsage",
    "MessageResponse",
    "MessageStartEvent",
    "MessageStopEvent",
    "MessageStreamEvent",
    "MessageUsage",
    "MessagesParams",
    "ParsedBetaMessage",
    "ParsedBetaTextBlock",
    "ParsedMessage",
    "ParsedTextBlock",
    "SignatureDelta",
    "StopReason",
    "TextBlock",
    "TextDelta",
    "ThinkingBlock",
    "ThinkingDelta",
    "ToolUseBlock",
]

StopReason = BetaStopReason
# anthropic releases before 2.24.0 lack "schema_enforcement_failed", which the API can still send.
_WireStopReason = StopReason | Literal["schema_enforcement_failed"]


class MessageIterationUsage(BetaMessageIterationUsage):
    """Usage of one sampling iteration of the requested model.

    Anthropic SDKs before 1.8 require ``model`` here, but a Messages stream can arrive
    without it (Otari relays code-execution turns that way), and strict
    validation would then reject the whole event. The SDK itself builds its
    objects without validating, so its own instances can lack it too.
    """

    model: str | None = None


IterationsUsage = list[
    Annotated[
        MessageIterationUsage
        | BetaCompactionIterationUsage
        | BetaAdvisorMessageIterationUsage
        | BetaFallbackMessageIterationUsage,
        Field(discriminator="type"),
    ]
]
"""Anthropic's ``BetaIterationsUsage``, with ``model`` optional on ``message`` iterations."""


class MessageUsage(AnthropicUsage):
    iterations: IterationsUsage | None = None
    speed: Literal["standard", "fast"] | None = None


TextBlock = AnthropicTextBlock

ToolUseBlock = AnthropicToolUseBlock


class ThinkingBlock(AnthropicThinkingBlock):
    signature: str = ""


CompactionBlock = BetaCompactionBlock
CompactionDelta = BetaCompactionContentBlockDelta


def _normalize_thinking_block(value: object) -> object:
    if isinstance(value, (AnthropicThinkingBlock, BetaThinkingBlock)) and not isinstance(value, ThinkingBlock):
        return ThinkingBlock.model_validate(value, from_attributes=True)
    return value


class _MessageContainerSkill(BaseModel):
    """Anthropic Messages container skill entry."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["anthropic", "custom"]
    skill_id: Annotated[str, Field(min_length=1, max_length=64)]
    version: Annotated[str, Field(min_length=1, max_length=64)] | None = None


class _MessageContainer(BaseModel):
    """Anthropic Messages container object with optional id and skills."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    skills: Annotated[list[_MessageContainerSkill], Field(max_length=20)] | None = None


def _normalize_container(value: object) -> object:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, dict):
        container = _MessageContainer.model_validate(value).model_dump(exclude_none=True)
        if not container:
            msg = "container object must set id, skills, or both"
            raise ValueError(msg)
        return container
    msg = "container must be a string container ID or an object with optional id and skills"
    raise ValueError(msg)


MessageContentBlock = Annotated[
    ThinkingBlock | AnthropicContentBlock | BetaContentBlock,
    BeforeValidator(_normalize_thinking_block),
]

ContentBlock = MessageContentBlock


class MessageResponse(AnthropicMessage):
    request_id: str | None = None
    """Otari request identifier. Set on the otari messages response and on its streaming message_start event. Other providers leave it unset."""

    container: BetaContainer | None = None  # type: ignore[assignment]
    content: list[MessageContentBlock]  # type: ignore[assignment]
    stop_reason: _WireStopReason | None = None  # type: ignore[assignment]
    usage: MessageUsage
    context_management: BetaContextManagementResponse | None = None
    diagnostics: BetaDiagnostics | None = None  # type: ignore[assignment]
    safeguard_results: list[dict[str, Any]] | None = None
    """Server-side auto-mode verdicts for the tool calls in this response."""


class MessageDelta(AnthropicMessageDelta):
    stop_reason: _WireStopReason | None = None  # type: ignore[assignment]
    safeguard_results: list[dict[str, Any]] | None = None
    """Server-side auto-mode verdicts, which arrive with the final delta."""


class MessageDeltaUsage(AnthropicMessageDeltaUsage):
    iterations: IterationsUsage | None = None


class MessageStartEvent(AnthropicMessageStartEvent):
    message: MessageResponse


class MessageDeltaEvent(AnthropicMessageDeltaEvent):
    delta: MessageDelta
    usage: MessageDeltaUsage
    context_management: BetaContextManagementResponse | None = None


class MessageStopEvent(AnthropicMessageStopEvent):
    message: MessageResponse | None = None
    """Accumulated message, populated only by providers with a native Anthropic Messages API."""


class ContentBlockStartEvent(AnthropicContentBlockStartEvent):
    content_block: MessageContentBlock  # type: ignore[assignment]


class ContentBlockDeltaEvent(AnthropicContentBlockDeltaEvent):
    delta: RawContentBlockDelta | CompactionDelta  # type: ignore[assignment]


class ContentBlockStopEvent(AnthropicContentBlockStopEvent):
    content_block: MessageContentBlock | None = None
    """Completed block, populated only by providers with a native Anthropic Messages API."""


MessageStreamEvent = (
    MessageStartEvent
    | MessageDeltaEvent
    | MessageStopEvent
    | ContentBlockStartEvent
    | ContentBlockDeltaEvent
    | ContentBlockStopEvent
)


class MessagesParams(BaseModel):
    """Normalized parameters for Anthropic Messages API."""

    model_config = ConfigDict(extra="forbid")

    model: str
    """Model identifier"""

    messages: list[dict[str, Any]]
    """List of messages for the conversation"""

    max_tokens: int
    """Maximum number of tokens to generate (required by Anthropic API)"""

    system: str | list[dict[str, Any]] | None = None
    """System prompt (string or list of content blocks with optional cache_control)"""

    temperature: float | None = None
    """Controls randomness in the response (0.0 to 1.0); Anthropic deprecates this for current Claude models."""

    top_p: float | None = None
    """Controls diversity via nucleus sampling; Anthropic deprecates this for current Claude models."""

    top_k: int | None = None
    """Only sample from the top K options for each subsequent token; Anthropic deprecates this for current Claude models."""

    stream: bool | None = None
    """Whether to stream the response"""

    stop_sequences: list[str] | None = None
    """Custom text sequences that will cause the model to stop generating"""

    tools: list[dict[str, Any]] | None = None
    """List of tools in Anthropic format ({name, description, input_schema})"""

    tool_choice: dict[str, Any] | None = None
    """Controls which tool the model uses"""

    metadata: dict[str, Any] | None = None
    """Request metadata"""

    safeguards: list[dict[str, Any]] | None = None
    """Server-side auto-mode safeguards, such as ``{"type": "dangerous_tool_use"}``.
    Anthropic judges the tool calls in the response and reports the verdicts in
    ``safeguard_results``."""

    thinking: dict[str, Any] | None = None
    """Thinking/reasoning configuration"""

    cache_control: dict[str, Any] | None = None
    """Cache control configuration for prompt caching"""

    prompt_cache_key: str | None = None
    """A key to use when reading from or writing to a provider's prompt cache."""

    service_tier: str | None = None
    """The service tier to use for this request."""

    inference_geo: str | None = None
    """Anthropic's region to run the request in, such as ``us``. When omitted, Anthropic uses the workspace's
    ``default_inference_geo``; the response reports where it ran in ``usage.inference_geo``."""

    container: Annotated[str | dict[str, Any] | None, BeforeValidator(_normalize_container)] = None
    """Container identifier, or an object with optional ``id`` and ``skills``.

    A string reuses an existing container. An object selects Skills for a fresh
    container (``skills`` without ``id``) or reuses a container while attaching
    Skills (``id`` plus ``skills``). Each skill requires ``type`` (``anthropic``
    or ``custom``) and ``skill_id``; ``version`` is optional.

    This matches Anthropic SDK ``MessageCreateParamsContainerParam``
    (``str | ContainerParams``). ``messages.create`` accepts the object on the GA path; any-llm
    does not infer a skills beta header. Tenant ownership, authorization,
    persistence, and cleanup remain application responsibilities.
    """

    context_management: dict[str, Any] | None = None
    """Anthropic context management configuration"""

    betas: list[str] | None = None
    """Anthropic beta identifiers"""

    output_format: type | dict[str, Any] | None = None
    """Structured output, mirroring Anthropic's ``messages.parse``/``output_config``.

    Either a Pydantic ``BaseModel`` subclass or dataclass **type**, or a raw Anthropic
    ``output_config`` **dict** (e.g. ``{"format": {"type": "json_schema", "schema": {...}}}``)
    for non-Pydantic JSON schemas. The bare ``format`` object
    (``{"type": "json_schema", "schema": {...}}``) is accepted as well. Anthropic sends a type
    to native ``messages.parse`` and a dict to native
    ``messages.create(output_config=...)``. Providers with native Messages structured-output
    support, such as Anthropic and Otari, keep these requests on their Messages APIs; other
    providers route schema-backed forms through the completion bridge. Non-streaming
    schema-backed requests return Anthropic's ``ParsedMessage``: its ``parsed_output`` holds the
    typed object for a type, or the parsed JSON (plain ``dict``/``list``) for a raw schema.
    Providers with native streaming support return schema-constrained Messages events when
    ``stream=True``.

    A dict that names a format but carries no usable schema raises ``InvalidRequestError`` on the
    bridged path rather than sending a ``response_format`` that constrains nothing. A dict without
    a format remains a provider-specific output configuration and returns a regular
    ``MessageResponse``.
    """
