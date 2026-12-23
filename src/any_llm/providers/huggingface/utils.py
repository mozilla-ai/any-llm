import uuid
from collections.abc import Iterable
from typing import Any, Literal, cast

from huggingface_hub.hf_api import ModelInfo as HfModelInfo
from huggingface_hub.inference._generated.types import (  # type: ignore[attr-defined]
    ChatCompletionStreamOutput as HuggingFaceChatCompletionStreamOutput,
)
from openai.lib._parsing import type_to_response_format_param

from any_llm.types.completion import (
    ChatCompletionChunk,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
    CompletionParams,
    CompletionUsage,
    Reasoning,
)
from any_llm.types.model import Model
from any_llm.utils.reasoning import normalize_reasoning_from_provider_fields_and_xml_tags
from any_llm.utils.token_limit import resolve_output_token_limit


def _create_openai_chunk_from_huggingface_chunk(
    chunk: HuggingFaceChatCompletionStreamOutput, *, chunk_id: str | None = None
) -> ChatCompletionChunk:
    """Convert a HuggingFace streaming chunk to OpenAI ChatCompletionChunk format.

    ``chunk_id`` is the id of the whole stream: OpenAI clients group the chunks
    of one completion by ``id``, so every chunk must reuse it. A direct
    conversion without one keeps its own generated id.
    """

    chunk_id = chunk_id or f"chatcmpl-{uuid.uuid4()}"
    created = chunk.created
    model = chunk.model

    choices = []
    hf_choices = chunk.choices

    for hf_choice in hf_choices:
        hf_delta = hf_choice.delta

        delta_dict: dict[str, Any] = {}
        if hf_delta.content is not None:
            delta_dict["content"] = hf_delta.content
        if hf_delta.role is not None:
            delta_dict["role"] = hf_delta.role
        if hasattr(hf_delta, "reasoning"):
            delta_dict["reasoning"] = hf_delta.reasoning

        normalize_reasoning_from_provider_fields_and_xml_tags(delta_dict, extract_unclosed_tags=False)

        openai_role = None
        if delta_dict.get("role"):
            openai_role = cast("Literal['developer', 'system', 'user', 'assistant', 'tool']", delta_dict["role"])

        reasoning_obj = None
        if delta_dict.get("reasoning") and isinstance(delta_dict["reasoning"], dict):
            if "content" in delta_dict["reasoning"]:
                reasoning_obj = Reasoning(content=delta_dict["reasoning"]["content"])

        delta = ChoiceDelta(
            content=delta_dict.get("content"),
            role=openai_role,
            reasoning=reasoning_obj,
        )

        if hf_delta.tool_calls:
            openai_tool_calls = []
            for idx, tc in enumerate(hf_delta.tool_calls):
                tc_index = tc.index if tc.index is not None else idx
                func = tc.function
                name = func.name if func else ""
                arguments = func.arguments if func else ""
                # OpenAI-style servers send the id and name only on a call's first delta. Later deltas must keep
                # the id absent: clients join deltas by id, so an id minted for each one splits one call into several.
                tc_id = tc.id or (f"call_{uuid.uuid4()}" if name else None)

                openai_tool_calls.append(
                    ChoiceDeltaToolCall(
                        index=tc_index,
                        id=tc_id,
                        type="function" if tc_id else None,
                        function=ChoiceDeltaToolCallFunction(
                            name=name,
                            arguments=arguments,
                        ),
                    )
                )
            delta.tool_calls = openai_tool_calls

        choice = ChunkChoice(
            index=hf_choice.index,
            delta=delta,
            finish_reason=cast(
                "Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call'] | None",
                hf_choice.finish_reason,
            ),
        )
        choices.append(choice)

    usage = None
    hf_usage = chunk.usage
    if hf_usage:
        prompt_tokens = hf_usage.prompt_tokens
        completion_tokens = hf_usage.completion_tokens
        total_tokens = hf_usage.total_tokens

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


def _convert_params(params: CompletionParams, **kwargs: dict[str, Any]) -> dict[str, Any]:
    """Convert CompletionParams to a dictionary of parameters for HuggingFace API."""

    result_kwargs: dict[str, Any] = kwargs.copy()

    if params.response_format is not None:
        result_kwargs["response_format"] = type_to_response_format_param(response_format=params.response_format)  # type: ignore[arg-type]

    result_kwargs.update(
        params.model_dump(
            exclude_none=True,
            exclude={
                "model_id",
                "messages",
                "response_format",
                "parallel_tool_calls",
                "max_tokens",
                "max_completion_tokens",
            },
        )
    )

    # `AsyncInferenceClient.chat_completion` types stop as a list, which is what TGI accepts.
    if isinstance(result_kwargs.get("stop"), str):
        result_kwargs["stop"] = [result_kwargs["stop"]]

    # `AsyncInferenceClient.chat_completion` only knows `max_tokens`, so the OpenAI name is mapped onto it.
    if (limit := resolve_output_token_limit(params)) is not None:
        result_kwargs["max_tokens"] = limit

    # `AsyncInferenceClient.chat_completion` has no `reasoning_effort` argument, but the
    # router reads the field from the request body, so it travels through `extra_body`.
    reasoning_effort = result_kwargs.pop("reasoning_effort", None)
    if reasoning_effort not in (None, "auto", "none"):
        extra_body = dict(result_kwargs.get("extra_body") or {})
        extra_body["reasoning_effort"] = reasoning_effort
        result_kwargs["extra_body"] = extra_body

    result_kwargs["model"] = params.model_id
    result_kwargs["messages"] = params.messages

    return result_kwargs


def _convert_models_list(models_list: Iterable[HfModelInfo]) -> list[Model]:
    return [
        Model(
            id=model.id,
            object="model",
            created=int(model.created_at.timestamp()) if model.created_at else 0,
            owned_by="huggingface",
        )
        for model in models_list
    ]
