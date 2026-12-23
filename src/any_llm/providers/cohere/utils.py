from collections.abc import Sequence
from typing import Any, Literal

from cohere import V2ChatResponse
from cohere.types import ListModelsResponse as CohereListModelsResponse
from cohere.types import Usage as CohereUsage

from any_llm.exceptions import UnsupportedParameterError
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Function,
    PromptTokensDetails,
    Reasoning,
    Usage,
)
from any_llm.types.model import Model
from any_llm.types.rerank import RerankMeta, RerankResponse, RerankResult, RerankUsage

_FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]

# Cohere reports its own finish reasons (COMPLETE, STOP_SEQUENCE, MAX_TOKENS, TOOL_CALL, ERROR,
# TIMEOUT). ERROR and TIMEOUT have no OpenAI equivalent, so they fall back to "stop" along with
# any reason a future SDK release adds.
_COHERE_FINISH_REASON_MAP: dict[str, _FinishReason] = {
    "COMPLETE": "stop",
    "STOP_SEQUENCE": "stop",
    "MAX_TOKENS": "length",
    "TOOL_CALL": "tool_calls",
}


def _map_cohere_finish_reason(finish_reason: Any) -> _FinishReason:
    if not isinstance(finish_reason, str):
        return "stop"
    return _COHERE_FINISH_REASON_MAP.get(finish_reason, "stop")


def _patch_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Patches messages for Cohere API compatibility.

    - Removes the 'name' field from tool messages.
    - Converts 'content' to 'tool_plan' in assistant messages with tool_calls, omitting it when
      'content' is absent, null, or empty (OpenAI makes it optional alongside tool_calls).
    - Validates the message sequence.
    - Refuses file content parts, which Cohere's chat ignores instead of rejecting.
    """
    patched_messages = []
    for i, message in enumerate(messages):
        content = message.get("content")
        if isinstance(content, list) and any(isinstance(part, dict) and part.get("type") == "file" for part in content):
            msg = "file content"
            raise UnsupportedParameterError(msg, "cohere", "Cohere chat accepts text and image_url content parts only.")
        patched_message = message.copy()
        if patched_message.get("role") == "tool":
            # Walk backwards past sibling tool messages to find the assistant message
            j = i - 1
            while j >= 0 and messages[j].get("role") == "tool":
                j -= 1
            if j < 0 or messages[j].get("role") != "assistant":
                msg = "A tool message must be preceded by an assistant message with tool_calls."
                raise ValueError(msg)
            patched_message.pop("name", None)
        if patched_message.get("role") == "assistant" and patched_message.get("tool_calls"):
            tool_plan = _tool_plan_from_content(patched_message.pop("content", None))
            # Cohere's tool_plan is an optional string; the SDK would send None as null, so omit it.
            if tool_plan:
                patched_message["tool_plan"] = tool_plan
        patched_messages.append(patched_message)
    return patched_messages


def _tool_plan_from_content(content: Any) -> str | None:
    """Flatten an OpenAI assistant `content` (absent, null, a string, or text parts) into a tool_plan string."""
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        )
    if isinstance(content, str):
        return content
    return None


def _create_openai_chunk_from_cohere_chunk(
    chunk: Any, model: str, *, chunk_id: str | None = None
) -> ChatCompletionChunk:
    """Convert Cohere streaming chunk to OpenAI ChatCompletionChunk format.

    Cohere's stream events carry no model id, so ``model`` is the id the request was made with.
    ``chunk_id`` is the id of the whole stream, which Cohere sends on its message-start event:
    OpenAI clients group the chunks of one completion by ``id``, so every chunk must reuse it.
    A conversion without one keeps its own id.
    """
    chunk_dict: dict[str, Any] = {
        "id": chunk_id or f"chatcmpl-{hash(str(chunk))}",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": model,
        "choices": [],
        "usage": None,
    }

    delta: dict[str, Any] = {}
    finish_reason = None

    chunk_type = getattr(chunk, "type", None)

    if chunk_type == "content-delta":
        if (
            hasattr(chunk, "delta")
            and chunk.delta
            and hasattr(chunk.delta, "message")
            and chunk.delta.message
            and hasattr(chunk.delta.message, "content")
            and chunk.delta.message.content
        ):
            content_obj = chunk.delta.message.content
            if hasattr(content_obj, "text") and content_obj.text:
                delta["content"] = content_obj.text
            elif hasattr(content_obj, "thinking") and content_obj.thinking:
                delta["reasoning"] = {"content": content_obj.thinking}

    elif chunk_type == "tool-plan-delta":
        # The text Cohere writes before its tool calls, which _convert_response returns as content.
        chunk_delta = getattr(chunk, "delta", None)
        chunk_message = getattr(chunk_delta, "message", None)
        tool_plan = getattr(chunk_message, "tool_plan", None)
        if tool_plan:
            delta["content"] = tool_plan

    elif chunk_type == "tool-call-start":
        if (
            hasattr(chunk, "delta")
            and chunk.delta
            and hasattr(chunk.delta, "message")
            and chunk.delta.message
            and hasattr(chunk.delta.message, "tool_calls")
            and chunk.delta.message.tool_calls
        ):
            tool_call = chunk.delta.message.tool_calls
            delta["tool_calls"] = [
                {
                    "index": chunk.index or 0,
                    "id": getattr(tool_call, "id", ""),
                    "type": "function",
                    "function": {
                        "name": getattr(tool_call.function, "name", "")
                        if hasattr(tool_call, "function") and tool_call.function
                        else "",
                        "arguments": "",
                    },
                }
            ]

    elif chunk_type == "tool-call-delta":
        if (
            hasattr(chunk, "delta")
            and chunk.delta
            and hasattr(chunk.delta, "message")
            and chunk.delta.message
            and hasattr(chunk.delta.message, "tool_calls")
            and chunk.delta.message.tool_calls
            and hasattr(chunk.delta.message.tool_calls, "function")
            and chunk.delta.message.tool_calls.function
        ):
            delta["tool_calls"] = [
                {
                    "index": chunk.index or 0,
                    "function": {
                        "arguments": getattr(chunk.delta.message.tool_calls.function, "arguments", ""),
                    },
                }
            ]

    elif chunk_type == "message-end":
        chunk_delta = getattr(chunk, "delta", None)
        finish_reason = _map_cohere_finish_reason(getattr(chunk_delta, "finish_reason", None))

        if (
            chunk_delta
            and hasattr(chunk_delta, "usage")
            and chunk_delta.usage
            and hasattr(chunk_delta.usage, "tokens")
            and chunk_delta.usage.tokens
        ):
            chunk_dict["usage"] = {
                "prompt_tokens": int(getattr(chunk_delta.usage.tokens, "input_tokens", 0) or 0),
                "completion_tokens": int(getattr(chunk_delta.usage.tokens, "output_tokens", 0) or 0),
                "total_tokens": int(
                    (getattr(chunk_delta.usage.tokens, "input_tokens", 0) or 0)
                    + (getattr(chunk_delta.usage.tokens, "output_tokens", 0) or 0)
                ),
                "prompt_tokens_details": _prompt_tokens_details(chunk_delta.usage),
            }

    choice_dict = {
        "index": 0,
        "delta": delta,
        "finish_reason": finish_reason,
        "logprobs": None,
    }

    chunk_dict["choices"] = [choice_dict]

    return ChatCompletionChunk.model_validate(chunk_dict)


def _prompt_tokens_details(usage: CohereUsage) -> PromptTokensDetails | None:
    """Map Cohere's top-level cached_tokens, the prompt tokens that hit its cache."""
    if usage.cached_tokens is None:
        return None
    return PromptTokensDetails(cached_tokens=int(usage.cached_tokens))


def _convert_response(response: V2ChatResponse, model: str) -> ChatCompletion:
    """Convert Cohere response to OpenAI ChatCompletion format directly."""
    prompt_tokens = 0
    completion_tokens = 0

    if response.usage and response.usage.tokens:
        prompt_tokens = int(response.usage.tokens.input_tokens or 0)
        completion_tokens = int(response.usage.tokens.output_tokens or 0)

    usage = CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=_prompt_tokens_details(response.usage) if response.usage else None,
    )

    if response.finish_reason == "TOOL_CALL" and response.message.tool_calls:
        message = ChatCompletionMessage(
            role="assistant",
            content=response.message.tool_plan,
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id=tc.id or "",
                    type="function",
                    function=Function(
                        name=tc.function.name if tc.function and tc.function.name else "",
                        arguments=tc.function.arguments if tc.function and tc.function.arguments else "",
                    ),
                )
                for tc in response.message.tool_calls
            ],
        )
        choice = Choice(index=0, finish_reason="tool_calls", message=message)
        return ChatCompletion(
            id=getattr(response, "id", ""),
            model=model,
            created=getattr(response, "created", 0),
            object="chat.completion",
            choices=[choice],
            usage=usage,
        )
    content = ""
    reasoning_content = None

    if response.message.content and len(response.message.content) > 0:
        for item in response.message.content:
            if hasattr(item, "type"):
                if item.type == "text" and hasattr(item, "text"):
                    content += item.text
                elif item.type == "thinking" and hasattr(item, "thinking"):
                    reasoning_content = Reasoning(content=item.thinking)

    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=None, reasoning=reasoning_content)
    finish_reason = _map_cohere_finish_reason(response.finish_reason)
    if finish_reason == "tool_calls":
        # Reaching this branch means Cohere reported TOOL_CALL without any usable tool calls;
        # reporting them anyway would break consumers that key off finish_reason.
        finish_reason = "stop"
    choice = Choice(
        index=0,
        finish_reason=finish_reason,
        message=message,
    )
    return ChatCompletion(
        id=getattr(response, "id", ""),
        model=model,
        created=getattr(response, "created", 0),
        object="chat.completion",
        choices=[choice],
        usage=usage,
    )


def _convert_cohere_rerank_response(response: Any) -> RerankResponse:
    """Convert a Cohere V2 rerank response to a normalized RerankResponse."""
    results = [
        RerankResult(
            index=r.index,
            relevance_score=r.relevance_score,
        )
        for r in response.results
    ]
    # Defensive: Cohere returns sorted but re-sort to guarantee the docstring contract
    results.sort(key=lambda r: r.relevance_score, reverse=True)

    meta = None
    if hasattr(response, "meta") and response.meta is not None:
        billed_units = None
        tokens = None
        if hasattr(response.meta, "billed_units") and response.meta.billed_units is not None:
            billed_units = {}
            if (
                hasattr(response.meta.billed_units, "search_units")
                and response.meta.billed_units.search_units is not None
            ):
                billed_units["search_units"] = float(response.meta.billed_units.search_units)
        if hasattr(response.meta, "tokens") and response.meta.tokens is not None:
            tokens = {}
            if hasattr(response.meta.tokens, "input_tokens") and response.meta.tokens.input_tokens is not None:
                tokens["input_tokens"] = int(response.meta.tokens.input_tokens)
        if billed_units or tokens:
            meta = RerankMeta(billed_units=billed_units or None, tokens=tokens or None)

    usage = None
    if meta and meta.tokens and "input_tokens" in meta.tokens:
        usage = RerankUsage(total_tokens=meta.tokens["input_tokens"])

    return RerankResponse(
        id=response.id,
        results=results,
        meta=meta,
        usage=usage,
    )


_EMBEDDING_TYPE_FIELDS = ("float_", "int8", "uint8", "binary", "ubinary")


def _extract_vectors(embeddings_data: Any) -> list[list[float]]:
    """Return the first non-empty embedding vectors from a Cohere EmbedByTypeResponseEmbeddings.

    Integer-typed fields (int8, uint8, binary, ubinary) are cast to float.
    """
    for field in _EMBEDDING_TYPE_FIELDS:
        vectors = getattr(embeddings_data, field, None)
        if vectors:
            return [[float(v) for v in vec] for vec in vectors]
    return []


def _convert_cohere_embedding_response(model: str, response: Any) -> CreateEmbeddingResponse:
    """Convert a Cohere EmbedByTypeResponse to an OpenAI CreateEmbeddingResponse."""
    vectors = _extract_vectors(response.embeddings)

    openai_embeddings = [Embedding(embedding=vector, index=i, object="embedding") for i, vector in enumerate(vectors)]

    prompt_tokens = 0
    total_tokens = 0
    if response.meta:
        # Cohere reports embed usage under meta.billed_units.input_tokens; meta.tokens is
        # typically null for embeddings, so fall back to billed_units to avoid reporting 0.
        # Use explicit None checks so an API-reported 0 is preserved rather than treated as absent.
        if response.meta.tokens is not None and response.meta.tokens.input_tokens is not None:
            prompt_tokens = int(response.meta.tokens.input_tokens)
        elif response.meta.billed_units is not None and response.meta.billed_units.input_tokens is not None:
            prompt_tokens = int(response.meta.billed_units.input_tokens)
        total_tokens = prompt_tokens

    return CreateEmbeddingResponse(
        data=openai_embeddings,
        model=model,
        object="list",
        usage=Usage(prompt_tokens=prompt_tokens, total_tokens=total_tokens),
    )


def _convert_models_list(response: CohereListModelsResponse) -> Sequence[Model]:
    """Converts a Cohere ListModelsResponse to a list of Model objects."""
    models = []
    if response.models:
        for model_data in response.models:
            models.append(
                Model(
                    id=model_data.name or "unknown",
                    created=0,  # Cohere doesn't provide this, so we use a default value
                    object="model",
                    owned_by="cohere",
                )
            )
    return models
