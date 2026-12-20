import json
import uuid
from typing import Any, Literal, cast

from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
    CompletionUsage,
)
from any_llm.types.model import Model
from any_llm.utils.structured_output import get_json_schema


def _convert_response(response: dict[str, Any]) -> ChatCompletion:
    """Convert Watsonx response to OpenAI ChatCompletion format."""
    choice_data = response["choices"][0]
    message_data = choice_data["message"]

    message = ChatCompletionMessage(
        content=message_data.get("content"),
        role=message_data.get("role", "assistant"),
        tool_calls=message_data.get("tool_calls"),
    )

    choice = Choice(
        finish_reason=choice_data.get("finish_reason", "stop"),
        index=choice_data.get("index", 0),
        message=message,
    )

    usage = None
    if "usage" in response:
        usage_data = response["usage"]
        usage = CompletionUsage(
            completion_tokens=usage_data.get("completion_tokens", 0),
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        )

    return ChatCompletion(
        id=response.get("id", ""),
        model=response.get("model", ""),
        object="chat.completion",
        created=response.get("created", 0),
        choices=[choice],
        usage=usage,
    )


def _convert_streaming_chunk(chunk: dict[str, Any], *, chunk_id: str | None = None) -> ChatCompletionChunk:
    """Convert Watsonx streaming chunk to OpenAI ChatCompletionChunk format.

    ``chunk_id`` is the id of the whole stream: OpenAI clients group the chunks
    of one completion by ``id``, so every chunk must reuse it. A direct
    conversion without one keeps its own generated id.
    """
    chunk_id = chunk_id or f"chatcmpl-{uuid.uuid4()}"
    created = chunk.get("created", 0)
    model = chunk.get("model", "")

    choices = []
    chunk_choices = chunk.get("choices", [])

    for i, chunk_choice in enumerate(chunk_choices):
        delta_data = chunk_choice.get("delta", {})
        content = delta_data.get("content")
        role = delta_data.get("role")

        openai_role = None
        if role:
            openai_role = cast("Literal['developer', 'system', 'user', 'assistant', 'tool']", role)

        delta = ChoiceDelta(content=content, role=openai_role)

        tool_calls_data = delta_data.get("tool_calls")
        if tool_calls_data:
            openai_tool_calls = []
            for idx, tc in enumerate(tool_calls_data):
                tc_index = tc.get("index") if tc.get("index") is not None else idx
                func = tc.get("function") or {}
                name = func.get("name", "")
                # OpenAI-style streams send the id and name only on a call's first delta. Later deltas must keep
                # the id absent: clients join deltas by id, so an id minted for each one splits one call into several.
                tc_id = tc.get("id") or (f"call_{uuid.uuid4()}" if name else None)
                openai_tool_calls.append(
                    ChoiceDeltaToolCall(
                        index=tc_index,
                        id=tc_id,
                        type="function" if tc_id else None,
                        function=ChoiceDeltaToolCallFunction(
                            name=name,
                            arguments=func.get("arguments", ""),
                        ),
                    )
                )
            delta.tool_calls = openai_tool_calls

        choice = ChunkChoice(
            index=i,
            delta=delta,
            finish_reason=cast(
                "Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call'] | None",
                chunk_choice.get("finish_reason"),
            ),
        )
        choices.append(choice)

    usage = None
    chunk_usage = chunk.get("usage")
    if chunk_usage:
        prompt_tokens = chunk_usage.get("prompt_tokens", 0)
        completion_tokens = chunk_usage.get("completion_tokens", 0)
        total_tokens = chunk_usage.get("total_tokens", 0)

        usage = CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    return ChatCompletionChunk(
        id=chunk_id,
        choices=choices,
        created=created,
        model=model,
        object="chat.completion.chunk",
        usage=usage,
    )


def _convert_structured_type_to_watsonx_json(
    response_format: type, messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Convert a structured type to an inline JSON instruction for Watsonx.

    This mirrors the generic JSON-mode prompt approach used for providers
    without native structured output support.
    """
    schema = get_json_schema(response_format)

    modified_messages = messages.copy()
    if modified_messages and modified_messages[-1]["role"] == "user":
        original_content = modified_messages[-1]["content"]
        json_instruction = f"""
Please respond with a JSON object that matches the following schema:

{json.dumps(schema, indent=2)}

Return the JSON object only, no other text, do not wrap it in ```json or ```.
"""
        content: str | list[Any]
        if isinstance(original_content, list):
            content = [{"type": "text", "text": json_instruction}, *original_content]
        else:
            content = f"{json_instruction}\n{original_content}\n"
        modified_messages[-1] = {**modified_messages[-1], "content": content}
    else:
        msg = "Last message is not a user message"
        raise ValueError(msg)

    return modified_messages


def _convert_models_list(models: dict[str, Any]) -> list[Model]:
    models_list = models.get("resources", [])
    created = 0  # watsonx doesn't provide a created timestamp
    return [Model(id=model["model_id"], object="model", created=created, owned_by="watsonx") for model in models_list]
