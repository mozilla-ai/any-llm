import json
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from mistralai.client.models import AssistantMessageContent as MistralAssistantMessageContent
from mistralai.client.models import CompletionEvent
from mistralai.client.models import ModelList as MistralModelList
from mistralai.client.models import ReferenceChunk as MistralReferenceChunk
from mistralai.client.models import TextChunk as MistralTextChunk
from mistralai.client.models import ThinkChunk as MistralThinkChunk
from mistralai.client.models.chatcompletionresponse import ChatCompletionResponse as MistralChatCompletionResponse
from mistralai.client.models.toolcall import ToolCall as MistralToolCall
from mistralai.client.types.basemodel import Unset

from any_llm.logging import logger
from any_llm.types.batch import Batch, BatchRequestCounts
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageToolCall,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
    CreateEmbeddingResponse,
    Embedding,
    Function,
    Reasoning,
    Usage,
)
from any_llm.types.model import Model
from any_llm.types.moderation import ModerationResponse, ModerationResult
from any_llm.utils.usage import completion_usage_from_dict

DEFAULT_TIMEOUT_HOURS = 24
DEFAULT_COMPLETION_WINDOW = f"{DEFAULT_TIMEOUT_HOURS}h"

if TYPE_CHECKING:
    from mistralai.client.models import BatchJob, ListBatchJobsResponse, UsageInfo
    from mistralai.client.models.embeddingresponse import EmbeddingResponse


# Mistral's non-streaming model_length means generation stopped at the model's context
# window, which is a truncation like OpenAI's length.
_MISTRAL_FINISH_REASON_MAP = {"model_length": "length"}


def _serialize_mistral_tool_arguments(arguments: dict[str, Any] | str) -> str:
    # Mistral may return arguments as an already-parsed dict; an empty dict must still serialize to "{}".
    return arguments if isinstance(arguments, str) else json.dumps(arguments)


def _convert_mistral_tool_calls_to_any_llm(
    tool_calls: list[MistralToolCall],
) -> list[ChatCompletionMessageToolCall] | None:
    """Convert Mistral tool calls to any-llm format."""
    if not tool_calls:
        return None

    any_llm_tool_calls: list[ChatCompletionMessageFunctionToolCall | ChatCompletionMessageToolCall] = []
    for tool_call in tool_calls:
        if not tool_call.id or not tool_call.function or not tool_call.function.name:
            continue

        any_llm_tool_call = ChatCompletionMessageFunctionToolCall(
            id=tool_call.id,
            type="function",
            function=Function(
                name=tool_call.function.name,
                arguments=_serialize_mistral_tool_arguments(tool_call.function.arguments),
            ),
        )
        any_llm_tool_calls.append(any_llm_tool_call)

    return any_llm_tool_calls


def _convert_mistral_streaming_tool_calls_to_any_llm(
    tool_calls: list[MistralToolCall],
) -> list[ChoiceDeltaToolCall] | None:
    """Convert Mistral streaming tool calls to any-llm format."""
    if not tool_calls:
        return None

    any_llm_tool_calls = []
    for tool_call in tool_calls:
        index = tool_call.index if tool_call.index is not None else 0
        arguments = _serialize_mistral_tool_arguments(tool_call.function.arguments)

        if tool_call.id and tool_call.function.name:
            openai_tool_call = ChoiceDeltaToolCall(
                index=index,
                id=tool_call.id,
                type="function",
                function=ChoiceDeltaToolCallFunction(name=tool_call.function.name, arguments=arguments),
            )
        elif arguments:
            # Models Mistral hosts from other vendors (DeepSeek, for one) stream a call the way
            # OpenAI does: its id and name on the first delta, then argument fragments that the
            # SDK fills with id=None and name="". Clients join those fragments by index.
            openai_tool_call = ChoiceDeltaToolCall(
                index=index, function=ChoiceDeltaToolCallFunction(arguments=arguments)
            )
        else:
            continue
        any_llm_tool_calls.append(openai_tool_call)

    return any_llm_tool_calls


def _extract_mistral_content_and_reasoning(
    content_data: MistralAssistantMessageContent,
) -> tuple[str | None, str | None, str | None]:
    """
    Extract text content, reasoning, and the thinking signature from Mistral's content structure.

    Mistral returns content as an array of objects, where reasoning is in a 'thinking' object.
    The signature, when present, has to be replayed with the thinking block on later turns.
    """

    text_parts = []
    reasoning_content = None
    thinking_signature = None

    for item in content_data:
        if isinstance(item, str):
            text_parts.append(item)
        else:
            if isinstance(item, MistralThinkChunk):
                if isinstance(item.signature, str):
                    thinking_signature = item.signature
                thinking_data = item.thinking
                if isinstance(thinking_data, list):
                    thinking_texts = []
                    for thinking_item in thinking_data:
                        if isinstance(thinking_item, MistralTextChunk):
                            thinking_texts.append(thinking_item.text)
                        elif isinstance(thinking_item, MistralReferenceChunk):
                            pass
                        else:
                            msg = f"Unsupported item type: {type(thinking_item)}"
                            raise ValueError(msg)
                    if thinking_texts:
                        reasoning_content = "\n".join(thinking_texts)
                elif isinstance(thinking_data, str):
                    reasoning_content = thinking_data
            elif isinstance(item, MistralTextChunk):
                text_parts.append(item.text)

    content = "".join(text_parts) if text_parts else None
    return content, reasoning_content, thinking_signature


def _split_response_tag_from_reasoning(
    content: str | None, reasoning_content: str | None
) -> tuple[str | None, str | None]:
    """Recover an answer that Mistral wrapped in `<response>` tags inside the thinking trace.

    Some Mistral reasoning models (e.g. Magistral) sometimes return an empty/None content
    and instead wrap the real answer in `<response>...</response>` inside the reasoning
    content. When that happens, pull the answer out of the reasoning and trim the reasoning
    down to what came before the opening tag.

    Used by both the non-streaming and streaming converters so the two paths can't drift
    apart again the way they did when this was only fixed in one of them (see #1302).

    Note: this only handles the tags landing in a single string. In streaming, if the
    `<response>` or `</response>` marker itself is split across two chunks, this will not
    catch it - each chunk's reasoning text is checked independently.
    """
    if (
        content is None
        and reasoning_content
        and "<response>" in reasoning_content
        and "</response>" in reasoning_content
    ):
        content = reasoning_content.split("<response>")[1].split("</response>")[0]
        reasoning_content = reasoning_content.split("<response>")[0]
    return content, reasoning_content


def _create_mistral_completion_from_response(
    response_data: MistralChatCompletionResponse, model: str
) -> ChatCompletion:
    """Create a ChatCompletion from Mistral response directly."""
    choices_out: list[Choice] = []

    for i, choice_data in enumerate(response_data.choices):
        message_data = choice_data.message
        # mistralai v2 types choice.message as Optional, but every chat-completion choice
        # carries a message in practice. Fail loudly if the SDK ever hands us None so we
        # do not silently emit a truncated ChatCompletion.
        if message_data is None:
            msg = "Mistral chat completion returned a choice without a message"
            raise ValueError(msg)

        if message_data.content:
            content, reasoning_content, thinking_signature = _extract_mistral_content_and_reasoning(
                message_data.content
            )
        else:
            content = None
            reasoning_content = None
            thinking_signature = None

        tool_calls_list: list[dict[str, Any]] | None = None
        if message_data.tool_calls is not None and not isinstance(message_data.tool_calls, Unset):
            tool_calls_list = []
            for tc in message_data.tool_calls:
                args: Any = tc.function.arguments if tc.function else None
                if isinstance(args, dict):
                    args = json.dumps(args)
                elif args is not None and not isinstance(args, str):
                    args = str(args)
                tool_calls_list.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name if tc.function else None,
                            "arguments": args,
                        },
                    }
                )

        tool_calls_final = (
            _convert_mistral_tool_calls_to_any_llm(message_data.tool_calls) if message_data.tool_calls else None
        )

        # if the content is none, see if it accidentally ended up in the reasoning content (aka <response>).
        # This is a bug in the mistral provider/model return
        content, reasoning_content = _split_response_tag_from_reasoning(content, reasoning_content)

        message = ChatCompletionMessage(
            role="assistant",
            content=content,
            tool_calls=tool_calls_final,
            reasoning=Reasoning(content=reasoning_content) if reasoning_content else None,
            extra_content={"mistral": {"signature": thinking_signature}} if thinking_signature else None,
        )

        choice = Choice(
            index=i,
            finish_reason=_MISTRAL_FINISH_REASON_MAP.get(choice_data.finish_reason, choice_data.finish_reason),
            message=message,
        )
        choices_out.append(choice)

    usage = None
    service_tier = None
    if response_data.usage:
        usage = completion_usage_from_dict(response_data.usage.model_dump())
        service_tier = _service_tier_from_usage(response_data.usage)

    return ChatCompletion(
        id=response_data.id,
        model=model,
        created=response_data.created,
        object="chat.completion",
        choices=choices_out,
        usage=usage,
        service_tier=service_tier,
    )


def _service_tier_from_usage(usage: "UsageInfo") -> str | None:
    # getattr because mistralai releases before `service_tier` was typed keep it as a pydantic
    # extra; newer releases model an absent value as `Unset()`, so only a string is a tier.
    tier = getattr(usage, "service_tier", None)
    return tier if isinstance(tier, str) else None


def _create_openai_chunk_from_mistral_chunk(event: CompletionEvent) -> ChatCompletionChunk:
    """Convert a Mistral CompletionEvent to OpenAI ChatCompletionChunk format."""
    chunk = event.data

    openai_choices = []
    for choice in chunk.choices:
        content = None
        reasoning_content = None
        thinking_signature = None

        if choice.delta.content:
            if isinstance(choice.delta.content, str):
                content = choice.delta.content
            elif isinstance(choice.delta.content, list):
                text_parts = []
                for part in choice.delta.content:
                    if isinstance(part, MistralThinkChunk):
                        if isinstance(part.signature, str):
                            thinking_signature = part.signature
                        thinking_data = part.thinking
                        thinking_texts = []
                        for thinking_item in thinking_data:
                            if isinstance(thinking_item, MistralTextChunk):
                                thinking_texts.append(thinking_item.text)
                            elif isinstance(thinking_item, MistralReferenceChunk):
                                pass
                            else:
                                msg = f"Unsupported thinking item type: {type(thinking_item)}"
                                raise ValueError(msg)
                        if thinking_texts:
                            reasoning_content = "\n".join(thinking_texts)
                    elif isinstance(part, MistralTextChunk):
                        text_parts.append(part.text)
                content = "".join(text_parts) if text_parts else None
            else:
                content = str(choice.delta.content)

        # Mirrors the non-streaming converter's recovery of an answer that Mistral wrapped
        # in <response> tags inside the thinking trace (see #1302). This only catches the
        # case where both tags land in the same chunk; see _split_response_tag_from_reasoning.
        content, reasoning_content = _split_response_tag_from_reasoning(content, reasoning_content)

        role = None
        if choice.delta.role:
            role = cast("Literal['developer', 'system', 'user', 'assistant', 'tool']", choice.delta.role)

        reasoning = None
        if reasoning_content:
            reasoning = Reasoning(content=reasoning_content)

        delta = ChoiceDelta(
            content=content,
            role=role,
            reasoning=reasoning,
            extra_content={"mistral": {"signature": thinking_signature}} if thinking_signature else None,
        )

        delta.tool_calls = None
        if choice.delta.tool_calls is not None and not isinstance(choice.delta.tool_calls, Unset):
            delta.tool_calls = _convert_mistral_streaming_tool_calls_to_any_llm(choice.delta.tool_calls)

        openai_choice = ChunkChoice(
            index=choice.index,
            delta=delta,
            finish_reason=choice.finish_reason,
        )
        openai_choices.append(openai_choice)

    usage = None
    service_tier = None
    if chunk.usage:
        usage = completion_usage_from_dict(chunk.usage.model_dump())
        service_tier = _service_tier_from_usage(chunk.usage)

    return ChatCompletionChunk(
        id=chunk.id,
        choices=openai_choices,
        created=chunk.created or 0,
        model=chunk.model,
        object="chat.completion.chunk",
        usage=usage,
        service_tier=service_tier,
    )


def _create_openai_embedding_response_from_mistral(
    mistral_response: "EmbeddingResponse",
) -> "CreateEmbeddingResponse":
    """Convert a Mistral EmbeddingResponse to OpenAI CreateEmbeddingResponse format."""

    openai_embeddings = []
    for embedding_data in mistral_response.data:
        embedding_vector = embedding_data.embedding or []

        openai_embedding = Embedding(embedding=embedding_vector, index=embedding_data.index or 0, object="embedding")
        openai_embeddings.append(openai_embedding)

    usage = Usage(
        prompt_tokens=mistral_response.usage.prompt_tokens or 0,
        total_tokens=mistral_response.usage.total_tokens or 0,
    )

    return CreateEmbeddingResponse(
        data=openai_embeddings,
        model=mistral_response.model,
        object="list",
        usage=usage,
    )


def _as_plain_dict(obj: Any) -> dict[str, Any]:
    """Return a dict for pydantic models / mappings / ``None``."""
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        dumped = obj.model_dump()
        return dumped if isinstance(dumped, dict) else {}
    if isinstance(obj, dict):
        return dict(obj)
    try:
        return dict(obj)
    except (TypeError, ValueError):
        return {}


def _create_openai_moderation_response_from_mistral(
    mistral_response: Any,
    *,
    include_raw: bool,
) -> ModerationResponse:
    """Convert a Mistral ``ModerationResponse`` to our OpenAI-compatible shape.

    Mistral returns ``categories`` and ``category_scores`` per item but has no
    ``flagged`` field. We synthesize ``flagged`` as ``any(categories.values())``
    to match the OpenAI contract. Mistral does not return
    ``category_applied_input_types``.
    """
    results: list[ModerationResult] = []
    for item in mistral_response.results:
        categories_raw = _as_plain_dict(item.categories)
        scores_raw = _as_plain_dict(item.category_scores)

        categories = {key: value for key, value in categories_raw.items() if isinstance(value, bool)}
        # ``bool`` is a subclass of ``int`` in Python; guard against bools
        # slipping into the numeric-scores dict.
        scores = {
            key: float(value)
            for key, value in scores_raw.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }

        flagged = any(categories.values())

        results.append(
            ModerationResult(
                flagged=flagged,
                categories=categories,
                category_scores=scores,
                category_applied_input_types=None,
                provider_raw=_as_plain_dict(item) if include_raw else None,
            )
        )

    # Mistral's classifier response does not include an ``id`` field, so we
    # synthesize a stable OpenAI-compatible identifier per spec §8.3. Fall
    # back to a provider-supplied id if one is ever added upstream.
    response_id = getattr(mistral_response, "id", None) or f"modr-{uuid.uuid4().hex[:24]}"
    return ModerationResponse(
        id=response_id,
        model=getattr(mistral_response, "model", "mistral-moderation-latest") or "mistral-moderation-latest",
        results=results,
    )


def _extract_reasoning_text(message: dict[str, Any]) -> str:
    """Extract the plain-text reasoning content from a message, regardless of its shape.

    ``reasoning`` may be a plain string (the OpenAI-wire-compatible serialized form) or a
    ``{"content": str}`` dict, depending on how the caller constructed the message. Without it,
    ``reasoning_content`` is used: the Messages bridge stores a replayed ``thinking`` block there.
    """
    reasoning = message.get("reasoning")
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, dict) and isinstance(content := reasoning.get("content"), str):
        return content
    reasoning_content = message.get("reasoning_content")
    if isinstance(reasoning_content, str):
        return reasoning_content
    return ""


def _extract_mistral_thinking_signature(message: dict[str, Any]) -> str | None:
    """Extract the thinking signature stored on a message's extra_content, if any."""
    extra_content = message.get("extra_content")
    if isinstance(extra_content, dict) and isinstance(mistral_extra := extra_content.get("mistral"), dict):
        signature = mistral_extra.get("signature")
        if isinstance(signature, str):
            return signature
    return None


def _build_mistral_assistant_content(message: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Rebuild an assistant message's content with a ThinkChunk for replay across turns.

    Mistral requires the full assistant message, thinking trace included, to be replayed on
    subsequent turns; dropping the trace measurably degrades output quality. Since any-llm
    normalizes the trace onto ``message.reasoning``, it has to be folded back into Mistral's
    chunked content shape on the way out. See
    https://docs.mistral.ai/studio-api/conversations/reasoning#multi-turn-conversations

    Returns None when there is nothing to rebuild, leaving the message untouched.
    """
    reasoning_text = _extract_reasoning_text(message)
    if not reasoning_text:
        return None

    content = message.get("content")
    if _is_empty_assistant_content(content):
        content = None
    elif not isinstance(content, str):
        # The caller already supplied provider-native content chunks; trust them as-is rather
        # than guessing how to merge a thinking block into them.
        return None

    think_chunk: dict[str, Any] = {"type": "thinking", "thinking": [{"type": "text", "text": reasoning_text}]}
    signature = _extract_mistral_thinking_signature(message)
    if signature is not None:
        think_chunk["signature"] = signature

    chunks: list[dict[str, Any]] = [think_chunk]
    if content:
        chunks.append({"type": "text", "text": content})
    return chunks


def _is_empty_assistant_content(content: Any) -> bool:
    """Whether assistant content is absent, an empty string, or only empty text parts."""
    if content is None or content == "":
        return True
    if isinstance(content, list):
        return all(isinstance(part, dict) and part.get("type") == "text" and not part.get("text") for part in content)
    return False


def _is_empty_assistant_message(message: dict[str, Any]) -> bool:
    """Whether a message is an assistant turn with no content, tool calls, or reasoning to replay."""
    return (
        message.get("role") == "assistant"
        and _is_empty_assistant_content(message.get("content"))
        and not message.get("tool_calls")
        and not _extract_reasoning_text(message)
    )


def _patch_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Patches messages for Mistral API compatibility.

    - Drops assistant messages that carry nothing, since Mistral rejects an empty assistant
      content and, when such a message ends the conversation, also rejects it as the last role.
    - Rebuilds assistant thinking blocks so reasoning traces survive multi-turn replay.
    - Inserts an assistant message with "OK" content between a tool message and a user message.
    - Validates the message sequence to ensure correctness.
    """
    messages = [msg for msg in messages if not _is_empty_assistant_message(msg)]
    processed_msg: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            rebuilt_content = _build_mistral_assistant_content(msg)
            if rebuilt_content is not None:
                msg = {**msg, "content": rebuilt_content}
        processed_msg.append(msg)
        if msg.get("role") == "tool":
            if i + 1 < len(messages) and messages[i + 1].get("role") == "user":
                # Mistral expects an assistant message after a tool message
                processed_msg.append({"role": "assistant", "content": "OK"})

    return processed_msg


def _convert_models_list(response: MistralModelList) -> Sequence[Model]:
    """Converts a Mistral ModelList to a list of Model objects."""
    models = []
    if response.data:
        for model_data in response.data:
            model_id = getattr(model_data, "id", None)
            if model_id is None:
                continue
            models.append(
                Model(
                    id=model_id,
                    created=getattr(model_data, "created", None) or 0,
                    object="model",
                    owned_by=getattr(model_data, "owned_by", None) or "mistral",
                )
            )
    return models


_MISTRAL_TO_OPENAI_STATUS_MAP: dict[str, str] = {
    "QUEUED": "validating",
    "RUNNING": "in_progress",
    "SUCCESS": "completed",
    "FAILED": "failed",
    "TIMEOUT_EXCEEDED": "expired",
    "CANCELLATION_REQUESTED": "cancelling",
    "CANCELLED": "cancelled",
}


def _convert_batch_job_to_openai(batch_job: "BatchJob") -> Batch:
    """Convert a Mistral BatchJob to OpenAI Batch format."""
    status = batch_job.status
    status_str = str(status.value if hasattr(status, "value") else status)  # type: ignore[union-attr]
    openai_status = _MISTRAL_TO_OPENAI_STATUS_MAP.get(status_str)
    if openai_status is None:
        logger.warning(f"Unknown Mistral batch status: {status_str}, defaulting to 'in_progress'")
        openai_status = "in_progress"

    request_counts = BatchRequestCounts(
        total=batch_job.total_requests,
        completed=batch_job.completed_requests,
        failed=batch_job.failed_requests,
    )

    input_file_id = batch_job.input_files[0] if batch_job.input_files else ""

    metadata: dict[str, str] | None = None
    if batch_job.metadata is not None and not isinstance(batch_job.metadata, Unset):
        metadata = {k: str(v) for k, v in batch_job.metadata.items()}

    output_file_id: str | None = None
    if batch_job.output_file is not None and not isinstance(batch_job.output_file, Unset):
        output_file_id = batch_job.output_file

    error_file_id: str | None = None
    if batch_job.error_file is not None and not isinstance(batch_job.error_file, Unset):
        error_file_id = batch_job.error_file

    started_at: int | None = None
    if batch_job.started_at is not None and not isinstance(batch_job.started_at, Unset):
        started_at = batch_job.started_at

    completed_at: int | None = None
    if batch_job.completed_at is not None and not isinstance(batch_job.completed_at, Unset):
        completed_at = batch_job.completed_at

    completion_window = DEFAULT_COMPLETION_WINDOW
    if hasattr(batch_job, "timeout_hours") and batch_job.timeout_hours is not None:
        if not isinstance(batch_job.timeout_hours, Unset):
            completion_window = f"{batch_job.timeout_hours}h"

    return Batch(
        id=batch_job.id,
        object="batch",
        endpoint=batch_job.endpoint,
        input_file_id=input_file_id,
        completion_window=completion_window,
        status=cast(
            "Literal['validating', 'failed', 'in_progress', 'finalizing', 'completed', 'expired', 'cancelling', 'cancelled']",
            openai_status,
        ),
        created_at=batch_job.created_at,
        in_progress_at=started_at,
        completed_at=completed_at,
        output_file_id=output_file_id,
        error_file_id=error_file_id,
        request_counts=request_counts,
        metadata=metadata,
    )


def _convert_batch_jobs_list(batch_jobs: "ListBatchJobsResponse") -> Sequence[Batch]:
    """Convert a Mistral ListBatchJobsResponse to a sequence of OpenAI Batch objects."""
    if batch_jobs.data is None:
        return []
    return [_convert_batch_job_to_openai(job) for job in batch_jobs.data]


class MixedModelError(ValueError):
    """Raised when a batch file contains requests with different model IDs."""

    def __init__(self, models_found: set[str]) -> None:
        self.models_found = models_found
        super().__init__(
            f"Mistral batch API requires all requests to use the same model. "
            f"Found {len(models_found)} different models: {sorted(models_found)}"
        )


def _parse_completion_window_to_hours(completion_window: str) -> int:
    """
    Convert OpenAI-style completion_window string to Mistral timeout_hours integer.

    OpenAI currently only supports "24h" as the completion_window value.
    This function parses that format (e.g., "24h", "48h") and returns the integer hours.

    Args:
        completion_window: OpenAI-style completion window string (e.g., "24h").

    Returns:
        Integer number of hours for Mistral's timeout_hours parameter.

    Raises:
        ValueError: If the format is not recognized.
    """
    window = completion_window.strip().lower()

    if not window:
        return DEFAULT_TIMEOUT_HOURS

    if not window.endswith("h"):
        msg = f"Invalid completion_window format: '{completion_window}'. Expected format like '24h'."
        raise ValueError(msg)

    try:
        hours = int(window[:-1])
    except ValueError:
        msg = f"Invalid completion_window format: '{completion_window}'. Expected format like '24h'."
        raise ValueError(msg) from None

    if hours <= 0:
        msg = f"completion_window must be positive, got: '{completion_window}'"
        raise ValueError(msg)

    return hours


def _validate_batch_file_models(file_content: str) -> str | None:
    """
    Validate that all requests in a JSONL batch file use the same model.

    Mistral's batch API requires specifying the model at the job level, not per-request.
    This function ensures all requests target the same model and returns that model ID.

    Args:
        file_content: The content of the JSONL batch file as a string.

    Returns:
        The model ID used across all requests, or None if no models are specified.

    Raises:
        MixedModelError: If different models are found in the batch file.
        ValueError: If the file is empty or contains invalid JSON.
    """
    if not file_content.strip():
        msg = "Input file is empty"
        raise ValueError(msg)

    lines = [line.strip() for line in file_content.strip().split("\n") if line.strip()]

    models_found: set[str] = set()

    for line_num, line in enumerate(lines, start=1):
        try:
            request = json.loads(line)
        except json.JSONDecodeError as e:
            line_desc = "first line" if line_num == 1 else f"line {line_num}"
            msg = f"Invalid JSONL format in {line_desc}: {e}"
            raise ValueError(msg) from e

        body = request.get("body", {})
        model = body.get("model")

        if model:
            models_found.add(model)

    if len(models_found) > 1:
        raise MixedModelError(models_found)

    return models_found.pop() if models_found else None
