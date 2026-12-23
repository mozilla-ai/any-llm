import json
import re
from collections.abc import Iterable, Iterator
from time import time
from typing import Any, Literal, cast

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
    CompletionParams,
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Function,
    Usage,
)
from any_llm.utils.token_limit import resolve_output_token_limit


def _convert_params(params: CompletionParams, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Convert CompletionParams to kwargs for SageMaker API."""
    result_kwargs: dict[str, Any] = kwargs.copy()

    # SageMaker LLM containers (TGI, vLLM, LMI) serve the OpenAI chat schema, which reads system
    # prompts from messages; TGI and vLLM ignore a top-level "system" field.
    result_kwargs["messages"] = list(params.messages)

    max_tokens = resolve_output_token_limit(params)
    if max_tokens is not None:
        result_kwargs["max_tokens"] = max_tokens
    if params.temperature is not None:
        result_kwargs["temperature"] = params.temperature
    if params.top_p is not None:
        result_kwargs["top_p"] = params.top_p
    if params.stop:
        # TGI reads stop as a list of strings and rejects a bare string.
        result_kwargs["stop"] = [params.stop] if isinstance(params.stop, str) else params.stop

    if params.tools:
        result_kwargs["tools"] = params.tools
        if params.tool_choice:
            result_kwargs["tool_choice"] = params.tool_choice

    return result_kwargs


def _convert_response(response: dict[str, Any], model: str) -> ChatCompletion:
    """Convert SageMaker response to OpenAI format."""
    choices_out: list[Choice] = []
    usage: CompletionUsage | None = None

    if "choices" in response:
        for choice_data in response["choices"]:
            message_data = choice_data.get("message", {})
            tool_calls: list[ChatCompletionMessageFunctionToolCall | ChatCompletionMessageToolCall] | None = None
            if message_data.get("tool_calls"):
                tool_calls = [
                    ChatCompletionMessageFunctionToolCall(
                        id=tc.get("id", f"call_{int(time())}"),
                        type="function",
                        function=Function(
                            name=tc["function"]["name"],
                            arguments=tc["function"]["arguments"],
                        ),
                    )
                    for tc in message_data["tool_calls"]
                ]

            message = ChatCompletionMessage(
                role=message_data.get("role", "assistant"),
                content=message_data.get("content"),
                tool_calls=tool_calls,
            )

            finish_reason = choice_data.get("finish_reason", "stop")
            choices_out.append(
                Choice(
                    index=choice_data.get("index", 0),
                    finish_reason=cast(
                        "Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call']", finish_reason
                    ),
                    message=message,
                )
            )
    else:
        content = None
        if "generated_text" in response:
            content = response["generated_text"]
        elif "outputs" in response:
            if isinstance(response["outputs"], list) and response["outputs"]:
                content = response["outputs"][0]
            else:
                content = response["outputs"]
        elif "content" in response:
            content = response["content"]
        else:
            content = str(response)

        message = ChatCompletionMessage(role="assistant", content=content, tool_calls=None)
        choices_out.append(
            Choice(
                index=0,
                finish_reason="stop",
                message=message,
            )
        )

    if "usage" in response:
        usage_data = response["usage"]
        usage = CompletionUsage(
            completion_tokens=usage_data.get("completion_tokens", 0),
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        )

    return ChatCompletion(
        id=response.get("id", f"chatcmpl-{int(time())}"),
        model=model,
        created=response.get("created", int(time())),
        object="chat.completion",
        choices=choices_out,
        usage=usage,
    )


def _parse_stream_line(line: bytes) -> dict[str, Any] | None:
    """Parse one line of a response stream, either JSON lines or server-sent events (`data: {...}`)."""
    try:
        payload = json.loads(line.strip().removeprefix(b"data:").decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


_MAX_STREAM_MESSAGE_BYTES = 1024 * 1024
_STREAM_WHITESPACE = re.compile(r"[ \t\r]+")


def _check_stream_message_size(size: int) -> None:
    if size > _MAX_STREAM_MESSAGE_BYTES:
        msg = f"SageMaker stream message exceeds {_MAX_STREAM_MESSAGE_BYTES} bytes"
        raise ValueError(msg)


def _iter_sagemaker_stream_lines(events: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Yield individual JSON objects from newline-delimited JSON or SSE payload parts."""
    decoder = json.JSONDecoder()
    pending = b""
    for event in events:
        part = event.get("PayloadPart", {}).get("Bytes", b"")
        segments = part.split(b"\n")
        for index, segment in enumerate(segments):
            # Preserve split UTF-8 sequences byte for byte until the next PayloadPart.
            line = (pending + segment).decode("utf-8", errors="surrogateescape")
            offset = 0
            while offset < len(line):
                whitespace = _STREAM_WHITESPACE.match(line, offset)
                if whitespace:
                    offset = whitespace.end()
                    if offset == len(line):
                        break

                start = offset
                if line.startswith("data:", offset):
                    start += len("data:")
                    whitespace = _STREAM_WHITESPACE.match(line, start)
                    if whitespace:
                        start = whitespace.end()
                if not line.startswith("{", start):
                    break

                try:
                    _, end = decoder.raw_decode(line, start)
                except json.JSONDecodeError:
                    break

                record = line[offset:end].encode("utf-8", errors="surrogateescape")
                _check_stream_message_size(len(record))
                offset = end
                yield {"PayloadPart": {"Bytes": record}}

            suffix = line[offset:].encode("utf-8", errors="surrogateescape")
            _check_stream_message_size(len(suffix))
            # A newline ends the record even when it is malformed or an SSE marker.
            pending = suffix if index == len(segments) - 1 else b""


def _create_openai_chunk_from_sagemaker_chunk(event: dict[str, Any], model: str) -> ChatCompletionChunk | None:
    """Create an OpenAI ChatCompletionChunk from a SageMaker streaming event."""
    if "PayloadPart" not in event:
        return None

    payload = _parse_stream_line(event["PayloadPart"].get("Bytes", b""))
    if payload is None:
        return None

    content: str | None = None
    finish_reason: Literal["stop", "length", "tool_calls"] | None = None
    tool_calls: list[ChoiceDeltaToolCall] | None = None

    if "token" in payload:
        content = payload["token"]["text"]
    elif "outputs" in payload:
        if isinstance(payload["outputs"], list) and payload["outputs"]:
            content = payload["outputs"][0].get("text", "")
        else:
            content = payload["outputs"].get("text", "")
    elif "generated_text" in payload:
        content = payload["generated_text"]
    elif payload.get("choices"):
        delta = payload["choices"][0].get("delta", {})
        content = delta.get("content")
        if delta.get("tool_calls"):
            tool_calls = [
                ChoiceDeltaToolCall(
                    index=tc.get("index", i),
                    id=tc.get("id"),
                    type="function" if tc.get("type") == "function" or tc.get("function") else None,
                    function=ChoiceDeltaToolCallFunction(
                        name=tc["function"].get("name"),
                        arguments=tc["function"].get("arguments"),
                    )
                    if tc.get("function")
                    else None,
                )
                for i, tc in enumerate(delta["tool_calls"])
            ]
        finish_reason_raw = payload["choices"][0].get("finish_reason")
        if finish_reason_raw == "length":
            finish_reason = "length"
        elif finish_reason_raw == "tool_calls":
            finish_reason = "tool_calls"
        elif finish_reason_raw:
            finish_reason = "stop"

    if payload.get("is_finished") and finish_reason is None:
        finish_reason = "stop"

    choices: list[ChunkChoice] = []
    # An OpenAI-compatible container sends its usage in a final chunk with no choices; keep it that way.
    if payload.get("choices") != []:
        delta = ChoiceDelta(content=content, role="assistant", tool_calls=tool_calls)
        choices.append(ChunkChoice(delta=delta, finish_reason=finish_reason, index=0))

    usage: CompletionUsage | None = None
    if usage_data := payload.get("usage"):
        usage = CompletionUsage(
            completion_tokens=usage_data.get("completion_tokens", 0),
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        )

    return ChatCompletionChunk(
        id=payload.get("id") or f"chatcmpl-{int(time())}",
        choices=choices,
        model=model,
        created=payload.get("created") or int(time()),
        object="chat.completion.chunk",
        usage=usage,
    )


def _create_openai_embedding_response_from_sagemaker(
    embedding_data: list[dict[str, Any]], model: str, total_tokens: int
) -> CreateEmbeddingResponse:
    """Convert SageMaker embedding response to OpenAI CreateEmbeddingResponse format."""
    openai_embeddings = []
    for data in embedding_data:
        openai_embedding = Embedding(embedding=data["embedding"], index=data["index"], object="embedding")
        openai_embeddings.append(openai_embedding)

    usage = Usage(
        prompt_tokens=total_tokens,
        total_tokens=total_tokens,
    )

    return CreateEmbeddingResponse(
        data=openai_embeddings,
        model=model,
        object="list",
        usage=usage,
    )
