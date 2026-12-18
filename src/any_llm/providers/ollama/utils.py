import json
import uuid
from datetime import UTC, datetime
from typing import Any, Literal, cast

from ollama import ChatResponse as OllamaChatResponse
from ollama import EmbedResponse
from ollama import ListResponse as OllamaListResponse
from ollama import Message as OllamaMessage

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
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Function,
    Reasoning,
    Usage,
)
from any_llm.types.model import Model
from any_llm.utils.reasoning import normalize_reasoning_from_provider_fields_and_xml_tags


def _map_ollama_done_reason(
    done_reason: str | None,
) -> Literal["stop", "length", "tool_calls", "content_filter", "function_call"]:
    """Normalize a terminal reason, using stop when Ollama has no OpenAI equivalent.

    Ollama's load/unload responses complete a model lifecycle operation without
    generating text. Missing and unknown reasons use the same stop fallback as
    other providers; they do not imply truncation, filtering, or a tool call.
    """
    match done_reason:
        case "stop" | "length" | "tool_calls" | "content_filter" | "function_call":
            return done_reason
        case _:
            return "stop"


def _convert_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI tool calls to the shape Ollama expects.

    Ollama takes `arguments` as a mapping, while OpenAI serializes it to a JSON string.
    """
    converted = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
        converted.append({"function": {"name": function["name"], "arguments": arguments}})
    return converted


def _create_openai_embedding_response_from_ollama(
    ollama_response: EmbedResponse,
) -> CreateEmbeddingResponse:
    """Convert an Ollama embedding response to OpenAI CreateEmbeddingResponse format."""

    openai_embeddings = []

    for index, embedding_vector in enumerate(ollama_response.embeddings):
        openai_embedding = Embedding(embedding=list(embedding_vector), index=index, object="embedding")
        openai_embeddings.append(openai_embedding)

    prompt_tokens = ollama_response.prompt_eval_count
    usage = Usage(
        prompt_tokens=prompt_tokens or 0,
        total_tokens=prompt_tokens or 0,
    )

    return CreateEmbeddingResponse(
        data=openai_embeddings,
        model=ollama_response.model or "unknown",
        object="list",
        usage=usage,
    )


def _extract_ollama_timing_details(response: OllamaChatResponse) -> dict[str, int]:
    """Return Ollama timing fields in nanoseconds, omitting the ones the provider did not report."""
    timing = {
        "total_duration": response.total_duration,
        "load_duration": response.load_duration,
        "prompt_eval_duration": response.prompt_eval_duration,
        "eval_duration": response.eval_duration,
    }
    return {field: value for field, value in timing.items() if value is not None}


def _ollama_timestamp_to_epoch(created_at: str) -> int:
    """Convert an Ollama RFC 3339 ``created_at`` string to Unix seconds."""
    parsed = datetime.fromisoformat(created_at)
    if parsed.tzinfo is None:
        # A naive datetime would otherwise be read in the host's local timezone.
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp())


def _create_openai_chunk_from_ollama_chunk(
    ollama_chunk: OllamaChatResponse, *, chunk_id: str | None = None
) -> ChatCompletionChunk:
    """Convert an Ollama streaming chunk to OpenAI ChatCompletionChunk format.

    ``chunk_id`` is the id of the whole stream: OpenAI clients group the chunks
    of one completion by ``id``, so every chunk must reuse it. A direct
    conversion without one keeps its own generated id.
    """

    message = ollama_chunk.message
    created_str = ollama_chunk.created_at
    created = _ollama_timestamp_to_epoch(created_str) if created_str else 0

    content = message.content

    role = None
    message_role = message.role
    if message_role:
        role = cast("Literal['developer', 'system', 'user', 'assistant', 'tool']", message_role)

    delta = ChoiceDelta(
        content=content, role=role, reasoning=Reasoning(content=message.thinking) if message.thinking else None
    )

    tool_calls = message.tool_calls
    if tool_calls:
        openai_tool_calls = []
        for tool_call in tool_calls:
            arguments = None
            func = tool_call.function
            func_args = func.arguments

            if isinstance(func_args, dict):
                arguments = json.dumps(func_args)

            openai_tool_call = ChoiceDeltaToolCall(
                index=0,
                id=str(uuid.uuid4()),
                type="function",
                function=ChoiceDeltaToolCallFunction(
                    name=func.name,
                    arguments=arguments,
                ),
            )
            openai_tool_calls.append(openai_tool_call)
        delta.tool_calls = openai_tool_calls

    choice = ChunkChoice(
        index=0,
        delta=delta,
        finish_reason=(
            _map_ollama_done_reason(ollama_chunk.done_reason)
            if ollama_chunk.done or ollama_chunk.done_reason is not None
            else None
        ),
    )

    usage = None
    prompt_tokens = ollama_chunk.prompt_eval_count
    completion_tokens = ollama_chunk.eval_count
    timing_details = _extract_ollama_timing_details(ollama_chunk)
    if prompt_tokens is not None or completion_tokens is not None or timing_details:
        usage = CompletionUsage.model_validate(
            {
                "prompt_tokens": prompt_tokens or 0,
                "completion_tokens": completion_tokens or 0,
                "total_tokens": (prompt_tokens or 0) + (completion_tokens or 0),
                **timing_details,
            }
        )

    return ChatCompletionChunk(
        id=chunk_id or f"chatcmpl-{uuid.uuid4()}",
        choices=[choice],
        created=created,
        model=ollama_chunk.model or "unknown",
        object="chat.completion.chunk",
        usage=usage,
    )


def _create_chat_completion_from_ollama_response(response: OllamaChatResponse) -> ChatCompletion:
    """Convert an Ollama completion response directly to an OpenAI-compatible ChatCompletion."""

    created_str = response.created_at
    if created_str is None:
        msg = "Expected Ollama to provide a created_at timestamp"
        raise ValueError(msg)

    created = _ollama_timestamp_to_epoch(created_str)

    prompt_tokens = response.prompt_eval_count or 0
    completion_tokens = response.eval_count or 0
    timing_details = _extract_ollama_timing_details(response)

    response_message: OllamaMessage = response.message
    if not response_message or not isinstance(response_message, OllamaMessage):
        msg = "Unexpected output from ollama"
        raise ValueError(msg)

    openai_tool_calls: list[ChatCompletionMessageToolCall] | None = None
    if response_message.tool_calls:
        openai_tool_calls = []
        for tool_call in response_message.tool_calls:
            raw_arguments = tool_call.function.arguments
            if isinstance(raw_arguments, dict):
                arguments_str = json.dumps(raw_arguments)
            elif isinstance(raw_arguments, str):
                arguments_str = raw_arguments
            else:
                arguments_str = json.dumps(raw_arguments) if raw_arguments is not None else "{}"
            openai_tool_calls.append(
                ChatCompletionMessageFunctionToolCall(
                    id=str(uuid.uuid4()),
                    type="function",
                    function=Function(
                        name=tool_call.function.name,
                        arguments=arguments_str,
                    ),
                )
            )
    if not response_message.thinking and response_message.content:
        # Ollama does not always route reasoning to its own thinking field, so fall back to the
        # tags in content. Parsing is delegated to the shared normalizer so this provider keeps
        # the same semantics as the others: every tagged block is collected, the surrounding
        # content survives instead of being truncated to whatever follows the last closing tag,
        # and the tag names stay in step with REASONING_FIELD_NAMES rather than being just <think>.
        message_dict: dict[str, Any] = {"content": response_message.content}
        normalize_reasoning_from_provider_fields_and_xml_tags(message_dict)
        reasoning = message_dict.get("reasoning")
        reasoning_text = reasoning.get("content") if isinstance(reasoning, dict) else None
        if reasoning_text:
            response_message.thinking = reasoning_text
        response_message.content = message_dict["content"]

    message = ChatCompletionMessage(
        role="assistant",
        content=response_message.content,
        tool_calls=openai_tool_calls,
        reasoning=Reasoning(content=response_message.thinking) if response_message.thinking else None,
    )

    finish_reason = "tool_calls" if openai_tool_calls else _map_ollama_done_reason(response.done_reason)

    choice = Choice(index=0, finish_reason=finish_reason, message=message)

    usage = CompletionUsage.model_validate(
        {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            **timing_details,
        }
    )

    return ChatCompletion(
        id=f"chatcmpl-{uuid.uuid4()}",
        model=response.model or "unknown",
        created=created,
        object="chat.completion",
        choices=[choice],
        usage=usage,
    )


def _convert_models_list(models_list: OllamaListResponse) -> list[Model]:
    models = models_list.models
    return [
        Model(
            id=model.model or "Unknown",
            object="model",
            created=int(model.modified_at.timestamp()) if model.modified_at else 0,
            owned_by="ollama",
        )
        for model in models
    ]
