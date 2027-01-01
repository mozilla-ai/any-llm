from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import BatchNotCompleteError, InvalidRequestError, ProviderError
from any_llm.logging import logger
from any_llm.types.batch import Batch, BatchRequestCounts, BatchResult, BatchResultError, BatchResultItem
from any_llm.types.completion import CompletionParams
from any_llm.types.messages import (
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    MessageDeltaEvent,
    MessageResponse,
    MessagesParams,
    MessageStartEvent,
    MessageStopEvent,
    MessageStreamEvent,
)
from any_llm.utils.messages_compat import prepare_blocks_for_native_messages, sampling_params_in_extra_body
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type, normalize_output_config

MISSING_PACKAGES_ERROR = None
try:
    from anthropic import AsyncAnthropic, transform_schema

    from .utils import (
        DEFAULT_MAX_TOKENS,
        _convert_models_list,
        _convert_params,
        _convert_response,
        _convert_tool_choice,
        _convert_tool_spec,
        _create_openai_chunk_from_anthropic_chunk,
        _StreamBlockState,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

    from anthropic import AsyncAnthropic, AsyncAnthropicVertex
    from anthropic.lib.streaming import MessageStreamEvent as AnthropicStreamEvent
    from anthropic.types import Message, RawMessageStreamEvent
    from anthropic.types.beta.parsed_beta_message import ParsedBetaMessage
    from anthropic.types.messages.message_batch import MessageBatch
    from anthropic.types.model_info import ModelInfo as AnthropicModelInfo
    from anthropic.types.parsed_message import ParsedMessage

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CreateEmbeddingResponse
    from any_llm.types.model import Model


_ANTHROPIC_TOOL_CHOICE_TYPES = frozenset({"auto", "any", "tool", "none"})

_COMPACTION_BETA = "compact-2026-01-12"
_COMPACTION_MIN_TRIGGER_TOKENS = 50_000
_CONTEXT_MANAGEMENT_BETA = "context-management-2025-06-27"

# The SDK's client-side non-streaming guard raises a bare ValueError beginning with this text. It
# is the only signal the SDK exposes for that condition (no error code or dedicated subtype), and
# it has stayed stable across SDK versions. Kept as a single named constant so this is the one
# documented point of coupling to the SDK's wording; the real-client test surfaces any future reword.
_NONSTREAMING_TIMEOUT_GUARD_MARKER = "Streaming is required"


@contextmanager
def _translating_nonstreaming_guard(provider: AnyLLM, max_tokens: int | None) -> Iterator[None]:
    """Translate the SDK's client-side non-streaming guard into an actionable any-llm error.

    The guard rejects a non-streaming request whose max_tokens could exceed the default
    per-request time limit, raising a bare ValueError before anything is sent. Any unrelated
    ValueError is left untouched.
    """
    try:
        yield
    except ValueError as exc:
        if not str(exc).startswith(_NONSTREAMING_TIMEOUT_GUARD_MARKER):
            raise
        msg = (
            f"A non-streaming request with max_tokens={max_tokens} can exceed the default "
            "per-request time limit, so it needs an explicit timeout. "
            "Pass a `timeout` (in seconds) or use `stream=True`."
        )
        raise InvalidRequestError(msg, original_exception=exc, provider_name=provider.PROVIDER_NAME) from exc


_ANTHROPIC_TO_OPENAI_STATUS_MAP: dict[str, str] = {
    "in_progress": "in_progress",
    "canceling": "cancelling",
    "canceled": "cancelled",
    "expired": "expired",
}


def _get_context_edit_value(edit: object, field: str) -> object:
    return edit.get(field) if isinstance(edit, Mapping) else getattr(edit, field, None)


def _get_context_edit_type(edit: object) -> str | None:
    edit_type = _get_context_edit_value(edit, "type")
    return edit_type if isinstance(edit_type, str) else None


def _validate_compaction_trigger(edit: object) -> None:
    trigger = _get_context_edit_value(edit, "trigger")
    if trigger is None or _get_context_edit_value(trigger, "type") != "input_tokens":
        return

    value = _get_context_edit_value(trigger, "value")
    if isinstance(value, bool) or not isinstance(value, int) or value < _COMPACTION_MIN_TRIGGER_TOKENS:
        msg = "compact_20260112 input_tokens trigger value must be an integer greater than or equal to 50000"
        raise ValueError(msg)


def _pop_anthropic_beta_header(kwargs: dict[str, Any]) -> list[str]:
    extra_headers = kwargs.get("extra_headers")
    if not isinstance(extra_headers, Mapping):
        return []

    header_betas: list[str] = []
    remaining_headers: dict[Any, Any] = {}
    found_beta_header = False
    for name, value in extra_headers.items():
        if isinstance(name, str) and name.lower() == "anthropic-beta":
            if isinstance(value, bytes):
                try:
                    value = value.decode()
                except UnicodeDecodeError:
                    remaining_headers[name] = value
                    continue
            if isinstance(value, str):
                found_beta_header = True
                header_betas.extend(beta.strip() for beta in value.split(",") if beta.strip())
            else:
                remaining_headers[name] = value
        else:
            remaining_headers[name] = value

    if found_beta_header:
        kwargs["extra_headers"] = remaining_headers
    return header_betas


def _messages_betas(params: MessagesParams, header_betas: list[str] | None = None) -> list[str]:
    betas = list(params.betas or [])
    has_explicit_betas = bool(params.betas or header_betas)
    if params.context_management is not None:
        edits = params.context_management.get("edits", [])
        if not isinstance(edits, list):
            msg = "context_management.edits must be a list"
            raise ValueError(msg)

        for edit in edits:
            edit_type = _get_context_edit_type(edit)
            inferred_beta = None
            if edit_type == "compact_20260112":
                _validate_compaction_trigger(edit)
                inferred_beta = _COMPACTION_BETA
            elif edit_type in {"clear_tool_uses_20250919", "clear_thinking_20251015"}:
                inferred_beta = _CONTEXT_MANAGEMENT_BETA

            if inferred_beta is not None and inferred_beta not in betas:
                betas.append(inferred_beta)
            elif inferred_beta is None and edit_type is not None and not has_explicit_betas:
                logger.warning(
                    "Cannot infer an Anthropic beta for context-management edit type %r; pass betas explicitly.",
                    edit_type,
                )

    for beta in header_betas or []:
        if beta not in betas:
            betas.append(beta)
    return betas


def _convert_anthropic_batch_to_openai(batch: MessageBatch) -> Batch:
    """Convert an Anthropic MessageBatch to OpenAI Batch format."""
    status_str = batch.processing_status
    openai_status: str
    if status_str == "ended":
        openai_status = "completed"
    else:
        mapped_status = _ANTHROPIC_TO_OPENAI_STATUS_MAP.get(status_str)
        if mapped_status is None:
            logger.warning("Unknown Anthropic batch status: %s, defaulting to 'in_progress'", status_str)
            openai_status = "in_progress"
        else:
            openai_status = mapped_status

    request_counts = BatchRequestCounts(
        total=(
            batch.request_counts.processing
            + batch.request_counts.succeeded
            + batch.request_counts.errored
            + batch.request_counts.canceled
            + batch.request_counts.expired
        ),
        completed=batch.request_counts.succeeded,
        failed=batch.request_counts.errored + batch.request_counts.canceled + batch.request_counts.expired,
    )

    created_at = int(batch.created_at.timestamp()) if batch.created_at else 0

    return Batch(
        id=batch.id,
        object="batch",
        endpoint="/v1/chat/completions",
        status=cast("Any", openai_status),
        created_at=created_at,
        completion_window="24h",
        request_counts=request_counts,
        input_file_id="",
        output_file_id=None,
        error_file_id=None,
        metadata=None,
    )


class BaseAnthropicProvider(AnyLLM, ABC):
    """
    Base provider for Anthropic-compatible services.

    This class provides a common foundation for providers that use Anthropic-compatible APIs.
    Subclasses need to override `_init_client()` for provider-specific client initialization.
    """

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = True
    SUPPORTS_EMBEDDING = False
    SUPPORTS_LIST_MODELS = False
    SUPPORTS_BATCH = True
    SUPPORTS_RERANK = False
    SUPPORTS_MESSAGES_NATIVE = True
    SUPPORTS_MESSAGES_STRUCTURED_OUTPUT_STREAMING = True

    # A thinking block is replayed with its text, which Anthropic rejects as modified when emptied.
    _REPLAYS_MESSAGE_REASONING: ClassVar[bool] = True

    # The Anthropic SDK accepts a per-request `timeout` on messages.create, so it forwards unchanged.
    TIMEOUT_SUPPORT = "native"
    MAX_RETRIES_SUPPORT = "native"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    client: AsyncAnthropic | AsyncAnthropicVertex

    @abstractmethod
    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for Anthropic API."""
        return _convert_params(params, **kwargs)

    @staticmethod
    @override
    def _convert_completion_response(response: Message) -> ChatCompletion:
        """Convert Anthropic Message to OpenAI ChatCompletion format."""
        return _convert_response(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(
        response: RawMessageStreamEvent | AnthropicStreamEvent, **kwargs: Any
    ) -> ChatCompletionChunk:
        """Convert Anthropic streaming chunk to OpenAI ChatCompletionChunk format."""
        model_id = kwargs.get("model_id", "unknown")
        open_blocks: dict[int, _StreamBlockState] | None = kwargs.get("open_blocks")
        return _create_openai_chunk_from_anthropic_chunk(response, model_id, open_blocks)

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Anthropic does not support embeddings."""
        msg = "Anthropic does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Anthropic does not support embeddings."""
        msg = "Anthropic does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_list_models_response(response: list[AnthropicModelInfo]) -> Sequence[Model]:
        """Convert Anthropic models list to OpenAI format."""
        return _convert_models_list(response)

    async def _stream_completion_async(self, **kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        """Handle streaming completion. Extracted to avoid generator issues.

        ``message_delta`` can carry a stop reason before the stream is finished. ``message_stop``
        is the event that ends every complete Anthropic stream, so a connection that closes
        without it is a cut-off response. Chunks already received are yielded first.
        """
        received_message_stop = False
        open_blocks: dict[int, _StreamBlockState] = {}
        async with self.client.messages.stream(**kwargs) as anthropic_stream:
            async for event in anthropic_stream:
                if event.type == "message_stop":
                    received_message_stop = True
                yield self._convert_completion_chunk_response(
                    event,
                    model_id=kwargs.get("model", "unknown"),
                    open_blocks=open_blocks,
                )

        if not received_message_stop:
            msg = "Completion stream ended before Anthropic sent message_stop."
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME)

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        kwargs["provider_name"] = self.PROVIDER_NAME
        converted_kwargs = self._convert_completion_params(params, **kwargs)

        if converted_kwargs.pop("stream", False):
            return self._stream_completion_async(**converted_kwargs)

        with _translating_nonstreaming_guard(self, converted_kwargs.get("max_tokens")):
            message = await self.client.messages.create(**converted_kwargs)

        return self._convert_completion_response(message)

    @override
    async def _amessages(
        self, params: MessagesParams, **kwargs: Any
    ) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
        """Native Anthropic Messages API pass-through.

        When ``output_format`` is a structured-output type, uses native ``messages.parse``
        and returns the SDK's ``ParsedMessage`` unchanged. The GA parse helper does not accept
        ``container``, so that combination uses ``messages.create`` with the equivalent
        schema and lets the public facade build the parsed result. When ``output_format`` is a
        raw ``output_config`` dict, passes it straight to native
        ``messages.create(output_config=...)`` and returns a ``MessageResponse`` (the base layer
        then builds the matching ``ParsedMessage`` from its JSON text). Streaming requests use
        ``messages.stream`` with the matching typed or raw output configuration.
        """
        header_betas = _pop_anthropic_beta_header(kwargs)
        betas = _messages_betas(params, header_betas)
        use_beta = params.context_management is not None or bool(betas)

        api_kwargs = params.model_dump(exclude_none=True, exclude={"output_format", "stream", "betas"})
        api_kwargs["messages"] = prepare_blocks_for_native_messages(api_kwargs["messages"])
        if betas:
            api_kwargs["betas"] = betas
        api_kwargs.update(kwargs)
        # No anthropic release types `safeguards` yet, so it rides the body rather than
        # the call's own keywords, which the SDK rejects as unexpected. A value the caller
        # set in extra_body still wins, as it does for inference_geo below.
        safeguards = api_kwargs.pop("safeguards", None)
        if safeguards is not None:
            api_kwargs["extra_body"] = {"safeguards": safeguards, **(api_kwargs.get("extra_body") or {})}
        api_kwargs = sampling_params_in_extra_body(api_kwargs)

        # GA, beta, and Vertex resources have incompatible SDK method overloads.
        # Keep the dynamic boundary here rather than duplicating request handling.
        messages_resource: Any
        if params.output_format is not None:
            messages_resource = self.client.beta.messages if use_beta else self.client.messages
            if params.stream:
                if is_structured_output_type(params.output_format):
                    api_kwargs["output_format"] = params.output_format
                else:
                    api_kwargs["output_config"] = normalize_output_config(cast("dict[str, Any]", params.output_format))
                return self._stream_messages_async(use_beta=use_beta, **api_kwargs)
            if is_structured_output_type(params.output_format):
                # The GA messages.parse() helper has no container parameter (still absent on
                # anthropic 1.17), so this combination has to go through messages.create(); the beta
                # helper does accept it.
                if params.container is not None and not use_beta:
                    output_config = {
                        "format": {
                            "type": "json_schema",
                            "schema": transform_schema(get_json_schema(params.output_format)),
                        }
                    }
                    with _translating_nonstreaming_guard(self, params.max_tokens):
                        message = await messages_resource.create(output_config=cast("Any", output_config), **api_kwargs)
                    return self._convert_native_message_to_response(message)
                if not use_beta and "inference_geo" in api_kwargs:
                    # The GA messages.parse() helper has no inference_geo parameter either (anthropic
                    # 1.17), so it rides the body; a value the caller set in extra_body still wins.
                    api_kwargs["extra_body"] = {
                        "inference_geo": api_kwargs.pop("inference_geo"),
                        **(api_kwargs.get("extra_body") or {}),
                    }
                with _translating_nonstreaming_guard(self, params.max_tokens):
                    parsed = await messages_resource.parse(output_format=params.output_format, **api_kwargs)
                return cast("ParsedMessage[Any] | ParsedBetaMessage[Any]", parsed)
            # Normalize here as well as on the bridge so a bare format object means the same
            # thing on both paths; the native API requires the output_config nesting.
            output_config = normalize_output_config(cast("dict[str, Any]", params.output_format))
            with _translating_nonstreaming_guard(self, params.max_tokens):
                message = await messages_resource.create(output_config=output_config, **api_kwargs)
            return self._convert_native_message_to_response(message)

        if params.stream:
            return self._stream_messages_async(use_beta=use_beta, **api_kwargs)

        messages_resource = self.client.beta.messages if use_beta else self.client.messages
        with _translating_nonstreaming_guard(self, params.max_tokens):
            response: Message = await messages_resource.create(**api_kwargs)
        return self._convert_native_message_to_response(response)

    async def _stream_messages_async(
        self, *, use_beta: bool = False, **kwargs: Any
    ) -> AsyncIterator[MessageStreamEvent]:
        """Stream Anthropic Messages API and yield SDK event types directly.

        As in ``_stream_completion_async``, a stream without ``message_stop`` was cut off.
        """
        event_types: dict[str, type[MessageStreamEvent]] = {
            "message_start": MessageStartEvent,
            "message_delta": MessageDeltaEvent,
            "message_stop": MessageStopEvent,
            "content_block_start": ContentBlockStartEvent,
            "content_block_delta": ContentBlockDeltaEvent,
            "content_block_stop": ContentBlockStopEvent,
        }

        messages_resource: Any = self.client.beta.messages if use_beta else self.client.messages

        received_message_stop = False
        async with messages_resource.stream(**kwargs) as stream:
            async for event in stream:
                if event.type == "message_stop":
                    received_message_stop = True
                event_model = event_types.get(event.type)
                if event_model is not None:
                    yield event_model.model_validate(event, from_attributes=True)

        if not received_message_stop:
            msg = "Messages stream ended before Anthropic sent message_stop."
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME)

    @staticmethod
    def _convert_native_message_to_response(message: Message) -> MessageResponse:
        """Convert an Anthropic SDK Message to our MessageResponse."""
        return MessageResponse.model_validate(message, from_attributes=True)

    @override
    async def _acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        """Create a batch job using the Anthropic Messages Batches API."""
        file_path = Path(input_file_path)
        file_content = await asyncio.to_thread(file_path.read_text)

        requests = []
        for line in file_content.strip().split("\n"):
            if not line.strip():
                continue
            entry = json.loads(line)
            body = entry.get("body", {})
            max_tokens = body.get("max_tokens")
            if max_tokens is None:
                max_tokens = DEFAULT_MAX_TOKENS
            params: dict[str, Any] = {
                "model": body.get("model", ""),
                "max_tokens": max_tokens,
                "messages": body.get("messages", []),
            }
            if "temperature" in body:
                params["temperature"] = body["temperature"]
            if "top_p" in body:
                params["top_p"] = body["top_p"]
            if "system" in body:
                params["system"] = body["system"]
            if body.get("thinking") is not None:
                params["thinking"] = body["thinking"]
            if body.get("tools"):
                params["tools"] = _convert_tool_spec(body["tools"], provider_name=self.PROVIDER_NAME)

            if params.get("tools"):
                tool_choice = body.get("tool_choice")
                parallel_tool_calls = body.get("parallel_tool_calls")
                if isinstance(tool_choice, dict) and tool_choice.get("type") in _ANTHROPIC_TOOL_CHOICE_TYPES:
                    # Already in Anthropic's format.
                    native_tool_choice = dict(tool_choice)
                    if parallel_tool_calls is not None and native_tool_choice["type"] != "none":
                        native_tool_choice.setdefault("disable_parallel_tool_use", not parallel_tool_calls)
                    params["tool_choice"] = native_tool_choice
                elif tool_choice is not None or parallel_tool_calls is not None:
                    params["tool_choice"] = _convert_tool_choice(
                        CompletionParams.model_construct(
                            tool_choice=tool_choice, parallel_tool_calls=parallel_tool_calls
                        )
                    )

            stop = body.get("stop_sequences")
            if stop is None:
                stop = body.get("stop")
            if stop is not None:
                params["stop_sequences"] = [stop] if isinstance(stop, str) else stop
            requests.append(
                {
                    "custom_id": entry["custom_id"],
                    "params": params,
                }
            )

        result = await self.client.messages.batches.create(requests=requests)  # type: ignore[arg-type]
        return _convert_anthropic_batch_to_openai(result)

    @override
    async def _aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch job using the Anthropic Messages Batches API."""
        result = await self.client.messages.batches.retrieve(batch_id)
        return _convert_anthropic_batch_to_openai(result)

    @override
    async def _acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Cancel a batch job using the Anthropic Messages Batches API."""
        result = await self.client.messages.batches.cancel(batch_id)
        return _convert_anthropic_batch_to_openai(result)

    @override
    async def _alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batch jobs using the Anthropic Messages Batches API."""
        list_kwargs: dict[str, Any] = {}
        if after:
            list_kwargs["after_id"] = after
        if limit:
            list_kwargs["limit"] = limit
        result = await self.client.messages.batches.list(**list_kwargs)
        return [_convert_anthropic_batch_to_openai(b) for b in result.data]

    @override
    async def _aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve the results of a completed batch job using the Anthropic Messages Batches API."""
        batch = await self.client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            openai_batch = _convert_anthropic_batch_to_openai(batch)
            raise BatchNotCompleteError(
                batch_id=batch_id,
                status=openai_batch.status or "unknown",
                provider_name=self.PROVIDER_NAME,
            )

        results: list[BatchResultItem] = []
        async for entry in await self.client.messages.batches.results(batch_id):
            item = BatchResultItem(custom_id=entry.custom_id)
            if entry.result.type == "succeeded":
                try:
                    item.result = _convert_response(entry.result.message)
                except ProviderError as e:
                    item.error = BatchResultError(code=e.code or "unknown", message=e.message)
            elif entry.result.type == "errored":
                err = entry.result.error
                item.error = BatchResultError(
                    code=err.error.type if err and err.error else "unknown",
                    message=err.error.message if err and err.error else "Unknown error",
                )
            else:
                item.error = BatchResultError(code=entry.result.type, message=f"Request {entry.result.type}")
            results.append(item)
        return BatchResult(results=results)
