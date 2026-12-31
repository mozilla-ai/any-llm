import base64
import copy
import json
from collections.abc import AsyncGenerator, AsyncIterator
from time import time
from typing import Any, Literal, cast
from uuid import uuid4

from typing_extensions import override

from any_llm.exceptions import InvalidRequestError, UnsupportedParameterError
from any_llm.logging import logger
from any_llm.types.batch import Batch, BatchRequestCounts, BatchResult, BatchResultError, BatchResultItem
from any_llm.types.completion import (
    CacheCreationTokenDetails,
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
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
    PromptTokensDetails,
    Reasoning,
    Usage,
)
from any_llm.utils.aio import aclose_quietly
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type
from any_llm.utils.token_limit import resolve_output_token_limit

INFERENCE_PARAMETERS = ["maxTokens", "temperature", "topP", "stopSequences"]

# Bedrock's Converse API has no native structured-output field. For Anthropic/Claude
# models we emulate `response_format` by forcing a single synthetic tool call whose
# input schema is the requested schema, then unwrapping that tool call's input back
# into `message.content` in `_convert_response`. Other Bedrock model families (Nova,
# Titan, Llama, ...) have no equivalent verified mechanism, so they keep raising.
_STRUCTURED_OUTPUT_TOOL_NAME = "any_llm_structured_output"

_FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]

# The Converse API reports nine stop reasons (botocore's bedrock-runtime service model, shape
# "StopReason"). OpenAI has no counterpart for "stop_sequence", "malformed_model_output" and
# "malformed_tool_use", so those fall through to the "stop" default along with any reason a
# future service model adds. The rest do have one, and without it a guardrail block or a
# context overflow looks like a normal completion to callers, including the structured-output
# guard in any_llm.py that is supposed to raise ContentFilterFinishReasonError.
BEDROCK_STOP_REASON_TO_FINISH_REASON: dict[str, _FinishReason] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "content_filtered": "content_filter",
    "guardrail_intervened": "content_filter",
}

REASONING_EFFORT_TO_THINKING_BUDGETS = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 24576,
    "xhigh": 32768,
    "max": 32768,
}


def _map_stop_reason(stop_reason: Any) -> _FinishReason:
    """Map a Converse API stopReason onto the OpenAI finish_reason vocabulary."""
    if not isinstance(stop_reason, str):
        return "stop"
    return BEDROCK_STOP_REASON_TO_FINISH_REASON.get(stop_reason, "stop")


def _is_anthropic_model(model_id: str) -> bool:
    """Return True if the Bedrock model id refers to an Anthropic Claude model.

    Matches both direct ids (``anthropic.claude-...``) and cross-region inference
    profile ids (``us.anthropic.claude-...``, ``eu.anthropic.claude-...``).
    """
    return "anthropic." in model_id


def _is_gpt_oss_model(model_id: str) -> bool:
    """Return True if the Bedrock model id refers to one of OpenAI's gpt-oss models, safeguard included."""
    return "openai.gpt-oss" in model_id


def _is_ergo_model(model_id: str) -> bool:
    """Return True if the Bedrock model id refers to Amazon's Ergo models."""
    return "amazon.ergo" in model_id


def _is_nova_2_lite_model(model_id: str) -> bool:
    """Return True if the Bedrock model id refers to Amazon Nova 2 Lite, the Nova model that reasons."""
    return "amazon.nova-2-lite" in model_id


def _is_grok_reasoning_model(model_id: str) -> bool:
    """Return True if the Bedrock model id refers to an xAI Grok model whose reasoning level can be set."""
    return any(family in model_id for family in _GROK_REASONING_MODEL_FAMILIES)


def _is_llama_model(model_id: str) -> bool:
    """Return True if the Bedrock model id refers to one of Meta's Llama models."""
    return "meta.llama" in model_id


def _client_side_stop_sequences(params: CompletionParams) -> list[str]:
    """Return the stop sequences applied here rather than sent, which is all of them for Ergo.

    Ergo refuses the Converse `stopSequences` field ("This model doesn't support the
    stopSequences field"), so its answer is cut at the earliest one instead.
    """
    if not params.stop or not _is_ergo_model(params.model_id):
        return []
    stops = [params.stop] if isinstance(params.stop, str) else params.stop
    return [stop for stop in stops if stop]


def _earliest_stop(text: str, stops: list[str]) -> int | None:
    """Return where the first of ``stops`` to occur in ``text`` begins, or None."""
    positions = [index for stop in stops if (index := text.find(stop)) != -1]
    return min(positions) if positions else None


def _cut_at_stop_sequence(completion: ChatCompletion, stops: list[str]) -> ChatCompletion:
    """Cut a completion's text at the earliest stop sequence, as the model would have stopped there.

    Nothing the model said past that point is kept, tool calls included. Usage is left as
    billed, since the model did generate those tokens.
    """
    choice = completion.choices[0]
    content = choice.message.content
    index = _earliest_stop(content, stops) if content else None
    if index is None:
        return completion
    choice.message.content = content[:index] if content else content
    choice.message.tool_calls = None
    choice.finish_reason = "stop"
    return completion


def _undecided_tail(text: str, stops: list[str]) -> int:
    """Return where the tail of ``text`` that could still grow into a stop sequence begins.

    That is the earliest index whose remaining text is a proper prefix of some stop sequence,
    or ``len(text)`` when no stop sequence could begin in the tail.
    """
    longest = max(len(stop) for stop in stops)
    for start in range(max(0, len(text) - longest + 1), len(text)):
        tail = text[start:]
        if any(len(tail) < len(stop) and stop.startswith(tail) for stop in stops):
            return start
    return len(text)


class _StopSequenceCutStream(AsyncIterator[ChatCompletionChunk]):
    """The stream `_cut_stream_at_stop_sequence` returns.

    ``aclose`` also closes the source, since closing an async generator that has not started
    skips its ``finally``, and the source would then stay open.
    """

    def __init__(self, stream: AsyncIterator[ChatCompletionChunk], stops: list[str]) -> None:
        self._source = stream
        self._chunks = _cut_chunks_at_stop_sequence(stream, stops)

    @override
    def __aiter__(self) -> "_StopSequenceCutStream":
        return self

    @override
    async def __anext__(self) -> ChatCompletionChunk:
        return await anext(self._chunks)

    async def aclose(self) -> None:
        await self._chunks.aclose()
        await aclose_quietly(self._source)


def _cut_stream_at_stop_sequence(
    stream: AsyncIterator[ChatCompletionChunk], stops: list[str]
) -> _StopSequenceCutStream:
    """Stream a completion cut at the earliest stop sequence, as `_cut_at_stop_sequence` cuts a whole one."""
    return _StopSequenceCutStream(stream, stops)


async def _cut_chunks_at_stop_sequence(
    stream: AsyncIterator[ChatCompletionChunk], stops: list[str]
) -> AsyncGenerator[ChatCompletionChunk]:
    """Yield the chunks of `stream` cut at the earliest stop sequence.

    Text that could still begin a stop sequence is held back until later text settles it, so a
    sequence split across chunks is found, and a match is only taken once no earlier sequence
    could still complete. Past a match nothing more is said, but the stream is read to its end
    so its finish and usage chunks still arrive.
    """
    pending = ""
    stopped = False
    try:
        async for chunk in stream:
            if not chunk.choices:
                yield chunk
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if stopped:
                delta.content = None
                delta.tool_calls = None
                delta.reasoning = None
                if choice.finish_reason is not None:
                    choice.finish_reason = "stop"
                if choice.finish_reason is not None or chunk.usage is not None:
                    yield chunk
                continue
            pending += delta.content or ""
            # The text is over once a tool call starts or the choice finishes, so nothing held can grow.
            text_over = bool(delta.tool_calls) or choice.finish_reason is not None
            match = _earliest_stop(pending, stops)
            settled = len(pending) if text_over else _undecided_tail(pending, stops)
            if match is not None and match <= settled:
                delta.content = pending[:match] or None
                delta.tool_calls = None
                pending = ""
                stopped = True
                if choice.finish_reason is not None:
                    choice.finish_reason = "stop"
                yield chunk
                continue
            delta.content = pending[:settled] or None
            pending = pending[settled:]
            yield chunk
    finally:
        await aclose_quietly(stream)


# The model families Bedrock prices prompt-cache reads and writes for. A cachePoint is sent only to
# these, since a Claude Code client marks every request and most Bedrock models do not cache.
_PROMPT_CACHING_MODEL_FAMILIES = ("anthropic.", "amazon.nova", "amazon.ergo")

# Bedrock refuses a request with more cache checkpoints than this.
_MAX_CACHE_POINTS = 4


def _supports_prompt_caching(model_id: str) -> bool:
    """Return True if the Bedrock model id belongs to a family that takes Converse cachePoint blocks."""
    return any(family in model_id for family in _PROMPT_CACHING_MODEL_FAMILIES)


def _cache_point(message: dict[str, Any], *, ttl: bool) -> dict[str, Any] | None:
    """Return the cachePoint block for a message carrying a `cache_control` breakpoint, or None.

    A breakpoint sits on the message, in the `extra_content` side-channel the Messages bridge
    fills, or on one of its content parts. With ``ttl``, the longest TTL any of them asks for is
    carried; without it the checkpoint takes the model's own TTL (Nova documents only five
    minutes, Ergo thirty), since a TTL the model does not support may be refused.
    """
    marks: list[Any] = [message.get("cache_control")]
    extra_content = message.get("extra_content")
    if isinstance(extra_content, dict):
        marks.append(extra_content.get("cache_control"))
    content = message.get("content")
    if isinstance(content, list):
        marks.extend(part.get("cache_control") for part in content if isinstance(part, dict))
    ttls = {mark.get("ttl") for mark in marks if isinstance(mark, dict) and mark.get("type") == "ephemeral"}
    if not ttls:
        return None
    cache_point: dict[str, Any] = {"type": "default"}
    if ttl and "1h" in ttls:
        cache_point["ttl"] = "1h"
    elif ttl and "5m" in ttls:
        cache_point["ttl"] = "5m"
    return {"cachePoint": cache_point}


def _drop_cache_points_not_after_user_text(messages: list[dict[str, Any]]) -> None:
    """Remove the cachePoint blocks that do not directly follow text in a user message.

    Ergo refuses a cachePoint on an assistant message ("This model doesn't support the cachePoint
    field for assistant messages") and one after a tool result ("Cache point cannot be inserted
    after the preceding content block for this model"), which a Claude Code client marks on every
    turn. Dropping the breakpoint caches a shorter prefix instead of failing the request.
    """
    for message in messages:
        kept: list[dict[str, Any]] = []
        for block in message["content"]:
            if "cachePoint" in block and (message["role"] != "user" or not kept or "text" not in kept[-1]):
                continue
            kept.append(block)
        message["content"][:] = kept


def _settle_cache_points(system: list[dict[str, Any]], messages: list[dict[str, Any]]) -> None:
    """Make the cachePoint blocks a request Bedrock accepts.

    Past Bedrock's limit the earliest are dropped, since a later one caches a longer prefix. Bedrock
    also refuses a 1h checkpoint after a shorter one, which hoisting a system message can produce,
    so such a checkpoint falls back to the default TTL.
    """
    contents = [system, *(message["content"] for message in messages)]
    excess = sum("cachePoint" in block for content in contents for block in content) - _MAX_CACHE_POINTS
    seen_shorter = False
    for content in contents:
        kept = []
        for block in content:
            if "cachePoint" not in block:
                kept.append(block)
            elif excess > 0:
                excess -= 1
            else:
                if block["cachePoint"].get("ttl") != "1h":
                    seen_shorter = True
                elif seen_shorter:
                    del block["cachePoint"]["ttl"]
                kept.append(block)
        content[:] = kept


def _reject_json_constant(constant: str) -> Any:
    """Refuse ``NaN`` and ``Infinity``, which Python's decoder accepts and JSON does not."""
    msg = f"{constant} is not JSON"
    raise ValueError(msg)


def _recover_text_tool_call(completion: ChatCompletion, tool_names: set[str]) -> ChatCompletion:
    """Turn an answer that is only a JSON call to a declared tool into that tool call.

    Llama on Converse sometimes writes the call in its own JSON format,
    ``{"type": "function", "name": ..., "parameters": {...}}``, as its whole text, which
    Converse returns as a text block ending the turn rather than as a ``toolUse`` block.
    Any other text, including JSON that names no declared tool, is left as the answer.
    """
    choice = completion.choices[0]
    message = choice.message
    if choice.finish_reason != "stop" or message.tool_calls or not message.content:
        return completion
    try:
        call = json.loads(message.content, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return completion
    if (
        not isinstance(call, dict)
        or not set(call) <= {"type", "name", "parameters"}
        or call.get("type", "function") != "function"
        or not isinstance(call.get("name"), str)
        or call["name"] not in tool_names
        or not isinstance(call.get("parameters"), dict)
    ):
        return completion
    try:
        # A number too large for a float decodes as inf, which is not JSON either.
        arguments = json.dumps(call["parameters"], allow_nan=False)
    except ValueError:
        return completion
    message.tool_calls = [
        ChatCompletionMessageFunctionToolCall(
            id=f"call_{uuid4().hex}",
            type="function",
            function=Function(name=call["name"], arguments=arguments),
        )
    ]
    message.content = None
    choice.finish_reason = "tool_calls"
    return completion


# gpt-oss takes OpenAI's own `reasoning_effort` field, which Converse forwards from
# `additionalModelRequestFields`. https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-openai.html
_GPT_OSS_REASONING_EFFORTS = ("low", "medium", "high")

# Ergo takes `reasoning.effort` in the same place. It refuses "none", so an effort that
# disables reasoning is left out rather than sent.
# https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
_ERGO_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Nova 2 Lite takes `reasoningConfig.maxReasoningEffort` and reasons only when asked, so an
# effort that disables reasoning is left out. At "high" it refuses a set `maxTokens`,
# `temperature` or `topP`, which are then left out too.
# https://docs.aws.amazon.com/nova/latest/nova2-userguide/extended-thinking.html
_NOVA_2_REASONING_EFFORTS = ("low", "medium", "high")
_NOVA_2_UNSET_AT_HIGH_EFFORT = ("maxTokens", "temperature", "topP")

# Grok 4.6 and 4.7 take `reasoning.effort`. Converse ignores a flat `reasoning_effort` for them
# without an error, so the request would run at the default level. They always reason, so an
# effort that disables reasoning is left out and the model's default applies.
# https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-xai-grok-4-6.html
# https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-xai-grok-4-7.html
_GROK_REASONING_MODEL_FAMILIES = ("xai.grok-4.6", "xai.grok-4.7")
_GROK_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")


def _response_format_schema(response_format: dict[str, Any] | type, provider_name: str) -> dict[str, Any]:
    """Return the JSON schema ``response_format`` names, refusing the shapes Bedrock cannot carry."""
    if is_structured_output_type(response_format):
        return get_json_schema(response_format)
    if not isinstance(response_format, dict):
        msg = f"Unsupported response_format: {response_format}"
        raise ValueError(msg)
    if response_format.get("type") == "json_schema":
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict) or not isinstance(json_schema.get("schema"), dict):
            msg = "response_format with type 'json_schema' must include a dict-valued 'json_schema.schema'"
            raise ValueError(msg)
        return cast("dict[str, Any]", json_schema["schema"])
    if response_format.get("type") == "json_object":
        msg = "response_format with type 'json_object'"
        raise UnsupportedParameterError(
            msg,
            provider_name,
            "Use a Pydantic model or json_schema format instead.",
        )
    msg = f"Unsupported response_format type: {response_format.get('type')}"
    raise ValueError(msg)


def _is_object_schema(node: dict[str, Any]) -> bool:
    """Return True if ``node`` is the schema of an object, however it spells the type."""
    declared = node.get("type")
    if declared == "object" or (isinstance(declared, list) and "object" in declared):
        return True
    return "properties" in node or "additionalProperties" in node


# The keywords whose value is a schema, grouped by the shape of that value. The walk follows
# these rather than every dictionary, since the maps that hold subschemas are not schemas
# themselves: a field named ``properties`` or ``additionalProperties`` would otherwise be read
# as the keyword it is named after, and a ``default`` or ``examples`` value would be rewritten.
_SCHEMA_MAP_KEYWORDS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_KEYWORDS = (
    "items",
    "additionalItems",
    "contains",
    "propertyNames",
    "not",
    "if",
    "then",
    "else",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_SCHEMA_LIST_KEYWORDS = ("allOf", "anyOf", "oneOf", "prefixItems")


def _require_closed_objects(schema: dict[str, Any], provider_name: str) -> None:
    """Set ``additionalProperties: false`` on every object schema in ``schema``, in place.

    Converse answers a native structured-output schema with a 400 when any object omits the
    keyword, and it accepts no other value, so a schema that maps keys to a value schema (a
    ``dict`` field, or ``extra="allow"``) has no native form to send and is refused here.
    """
    if _is_object_schema(schema):
        additional = schema.get("additionalProperties", False)
        if additional is not False:
            msg = "response_format schema with additionalProperties other than false"
            raise UnsupportedParameterError(
                msg,
                provider_name,
                "Bedrock structured output requires additionalProperties: false on every object, so a "
                "map-shaped schema cannot be sent. Name the fields instead of mapping keys to a schema.",
            )
        schema["additionalProperties"] = False

    for keyword in _SCHEMA_MAP_KEYWORDS:
        subschemas = schema.get(keyword)
        if isinstance(subschemas, dict):
            for subschema in subschemas.values():
                if isinstance(subschema, dict):
                    _require_closed_objects(subschema, provider_name)
    for keyword in _SCHEMA_KEYWORDS:
        subschema = schema.get(keyword)
        if isinstance(subschema, dict):
            _require_closed_objects(subschema, provider_name)
        elif isinstance(subschema, list):
            # Draft-07 spells tuple validation as a list under `items`.
            for item in subschema:
                if isinstance(item, dict):
                    _require_closed_objects(item, provider_name)
    for keyword in _SCHEMA_LIST_KEYWORDS:
        subschemas = schema.get(keyword)
        if isinstance(subschemas, list):
            for subschema in subschemas:
                if isinstance(subschema, dict):
                    _require_closed_objects(subschema, provider_name)


def _native_structured_output_schema(response_format: dict[str, Any] | type, provider_name: str) -> dict[str, Any]:
    """Return the schema in the shape Converse's native structured output validates.

    The walk works on a copy: the forced-tool emulation sends the caller's schema unchanged,
    and a caller's own dict is theirs to keep.
    https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
    """
    schema = copy.deepcopy(_response_format_schema(response_format, provider_name))
    _require_closed_objects(schema, provider_name)
    return schema


def _convert_response_format_to_tool_spec(response_format: dict[str, Any] | type, provider_name: str) -> dict[str, Any]:
    """Convert an any-llm response_format into a synthetic Bedrock toolSpec.

    Claude models on Bedrock have no native structured-output field, but reliably
    support forcing a single tool call. Wrapping the requested JSON schema as a
    tool's input schema lets us emulate `response_format` via `toolChoice`.
    """
    return {
        "toolSpec": {
            "name": _STRUCTURED_OUTPUT_TOOL_NAME,
            "description": "Provide the response matching the required schema.",
            "inputSchema": {"json": _response_format_schema(response_format, provider_name)},
        }
    }


def _convert_response_format_to_output_config(
    response_format: dict[str, Any] | type, provider_name: str
) -> dict[str, Any]:
    """Convert an any-llm response_format into Converse's native structured-output `outputConfig`.

    Ergo validates the schema itself, so the format travels here rather than as a forced
    tool call, and Converse takes the schema as a JSON string.
    https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
    """
    json_schema: dict[str, Any] = {
        "schema": json.dumps(_native_structured_output_schema(response_format, provider_name)),
        "name": "structured_output",
    }
    if isinstance(response_format, dict) and isinstance(response_format.get("json_schema"), dict):
        named = response_format["json_schema"]
        json_schema["name"] = named.get("name") or json_schema["name"]
        if named.get("description"):
            json_schema["description"] = named["description"]
    return {"textFormat": {"type": "json_schema", "structure": {"jsonSchema": json_schema}}}


def _check_no_reserved_tool_name_collision(tools: list[dict[str, Any]] | None) -> None:
    """Guard against a user-defined tool shadowing the synthetic structured-output tool.

    `_convert_response` unwraps a tool call named `_STRUCTURED_OUTPUT_TOOL_NAME` into
    `message.content` instead of `tool_calls`. If a user's own tool happened to use that
    same name, a genuine call to it would be silently misinterpreted as structured output
    (and, when combined with `response_format`, would produce a duplicate tool spec).
    """
    if not tools:
        return
    for tool in tools:
        if tool.get("function", {}).get("name") == _STRUCTURED_OUTPUT_TOOL_NAME:
            msg = (
                f"Tool name '{_STRUCTURED_OUTPUT_TOOL_NAME}' is reserved by any-llm for "
                "emulating response_format on bedrock and cannot be used as a tool name."
            )
            raise InvalidRequestError(msg, provider_name="bedrock")


def _build_tool_config(params: CompletionParams) -> dict[str, Any] | None:
    """Build the `toolConfig` kwarg for the Converse API, if tools or response_format were requested.

    Handles both plain tool-calling and the `response_format`-as-forced-tool-call emulation
    (see `_convert_response_format_to_tool_spec`), keeping that branching out of `_convert_params`.
    """
    _check_no_reserved_tool_name_collision(params.tools)

    if params.response_format is None or _is_ergo_model(params.model_id):
        # Ergo carries a format in `outputConfig` (see `_convert_response_format_to_output_config`),
        # so it keeps its own tools instead of forcing the structured-output one.
        if params.tool_choice == "none":
            # Converse has no "none" choice, so the tools are withheld; `_replayed_tool_config`
            # still declares the ones the history called, which Converse requires.
            return None
        tool_config = _convert_tool_spec(params.tools or [], params.tool_choice)
        if (
            "toolChoice" in tool_config
            and params.reasoning_effort is not None
            and params.reasoning_effort not in ("auto", "none")
            and not _is_gpt_oss_model(params.model_id)
            and not _is_ergo_model(params.model_id)
            and not _is_nova_2_lite_model(params.model_id)
            and not _is_grok_reasoning_model(params.model_id)
        ):
            msg = "tool_choice with reasoning_effort"
            raise UnsupportedParameterError(
                msg,
                "bedrock",
                "Claude rejects forced tool use with manual extended thinking. Use tool_choice='auto' "
                "or disable reasoning_effort to force a tool.",
            )
        return tool_config if params.tools else None

    if _is_gpt_oss_model(params.model_id):
        # Converse accepts `outputConfig` for gpt-oss but does not hold the model to the schema:
        # live runs answered prose before the JSON ("2+2 equals {...}") or stopped mid-object.
        msg = "response_format"
        raise UnsupportedParameterError(
            msg, "bedrock", "Bedrock does not constrain gpt-oss output to a schema, so the answer may not be JSON."
        )
    if not _is_anthropic_model(params.model_id):
        msg = "response_format"
        raise UnsupportedParameterError(
            msg,
            "bedrock",
            "Check the following links:\n- https://docs.aws.amazon.com/nova/latest/userguide/prompting-structured-output.html",
        )
    if params.stream:
        msg = "response_format with stream=True"
        raise UnsupportedParameterError(
            msg,
            "bedrock",
            "response_format is emulated via a forced tool call, which Bedrock's streaming API "
            "surfaces as tool-call deltas rather than text content. Use stream=False instead.",
        )
    if params.reasoning_effort is not None and params.reasoning_effort not in ("auto", "none"):
        # Bedrock maps reasoning_effort to Anthropic's manual extended thinking
        # (reasoning_config type "enabled" with budget_tokens), and forced tool use
        # is rejected in that mode, which is how response_format is emulated here.
        # https://platform.claude.com/docs/en/build-with-claude/thinking#thinking-with-tool-use
        msg = "response_format with reasoning_effort"
        raise UnsupportedParameterError(
            msg,
            "bedrock",
            "response_format is emulated via a forced tool call, which Claude rejects when extended "
            "thinking is enabled. Drop reasoning_effort (or set it to 'none') to use response_format.",
        )

    tool_config = _convert_tool_spec(params.tools, None) if params.tools else {"tools": []}
    tool_config["tools"].append(_convert_response_format_to_tool_spec(params.response_format, "bedrock"))
    forced_choice = {"tool": {"name": _STRUCTURED_OUTPUT_TOOL_NAME}}
    if params.tool_choice == "none":
        msg = "tool_choice='none' with response_format"
        raise UnsupportedParameterError(
            msg,
            "bedrock",
            "response_format is emulated via a forced tool call, which tool_choice='none' forbids.",
        )
    requested_choice = _convert_tool_choice(
        params.tool_choice, {tool["toolSpec"]["name"] for tool in tool_config["tools"]}
    )
    if requested_choice is not None and requested_choice not in ({"any": {}}, forced_choice):
        msg = "tool_choice with response_format"
        raise UnsupportedParameterError(
            msg,
            "bedrock",
            "response_format requires the reserved structured-output tool. Drop the named tool_choice "
            "or omit response_format to force a different tool.",
        )
    tool_config["toolChoice"] = forced_choice
    return tool_config


def _convert_params(params: CompletionParams, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Convert CompletionParams to kwargs for AWS API."""
    result_kwargs: dict[str, Any] = kwargs.copy()

    tool_config = _build_tool_config(params)
    if tool_config is not None:
        result_kwargs["toolConfig"] = tool_config

    reasoning_enabled = params.reasoning_effort is not None and params.reasoning_effort not in ("auto", "none")
    # An ARN (application inference profile, provisioned throughput, custom or imported model)
    # may front a Claude model without naming it, so it keeps the Claude shape rather than being refused.
    opaque_arn = params.model_id.startswith("arn:")
    gpt_oss = _is_gpt_oss_model(params.model_id)
    ergo = _is_ergo_model(params.model_id)
    nova_2 = _is_nova_2_lite_model(params.model_id)
    grok = _is_grok_reasoning_model(params.model_id)
    if reasoning_enabled and gpt_oss and params.reasoning_effort not in _GPT_OSS_REASONING_EFFORTS:
        msg = f"reasoning_effort '{params.reasoning_effort}'"
        raise UnsupportedParameterError(
            msg, "bedrock", f"gpt-oss on Bedrock takes one of: {', '.join(_GPT_OSS_REASONING_EFFORTS)}."
        )
    if reasoning_enabled and ergo and params.reasoning_effort not in _ERGO_REASONING_EFFORTS:
        msg = f"reasoning_effort '{params.reasoning_effort}'"
        raise UnsupportedParameterError(
            msg, "bedrock", f"Amazon Ergo on Bedrock takes one of: {', '.join(_ERGO_REASONING_EFFORTS)}."
        )
    if reasoning_enabled and nova_2 and params.reasoning_effort not in _NOVA_2_REASONING_EFFORTS:
        msg = f"reasoning_effort '{params.reasoning_effort}'"
        raise UnsupportedParameterError(
            msg, "bedrock", f"Amazon Nova 2 Lite on Bedrock takes one of: {', '.join(_NOVA_2_REASONING_EFFORTS)}."
        )
    if reasoning_enabled and grok and params.reasoning_effort not in _GROK_REASONING_EFFORTS:
        msg = f"reasoning_effort '{params.reasoning_effort}'"
        raise UnsupportedParameterError(
            msg, "bedrock", f"xAI Grok on Bedrock takes one of: {', '.join(_GROK_REASONING_EFFORTS)}."
        )
    if (
        reasoning_enabled
        and not (gpt_oss or ergo or nova_2 or grok)
        and not _is_anthropic_model(params.model_id)
        and not opaque_arn
    ):
        # `reasoning_config` with `budget_tokens` is Claude's extended thinking; other model
        # families on Bedrock each take their own reasoning field, and reject this object.
        msg = "reasoning_effort"
        raise UnsupportedParameterError(
            msg,
            "bedrock",
            "reasoning_effort is only translated for Anthropic Claude models on Bedrock. For other models, "
            "pass the model's own reasoning field in additionalModelRequestFields.",
        )

    inference_config: dict[str, Any] = {}
    max_tokens = resolve_output_token_limit(params)
    if max_tokens:
        inference_config["maxTokens"] = max_tokens
    if params.temperature is not None:
        inference_config["temperature"] = params.temperature
    if params.top_p is not None:
        inference_config["topP"] = params.top_p
    if params.stop and not ergo:
        inference_config["stopSequences"] = [params.stop] if isinstance(params.stop, str) else params.stop
    if reasoning_enabled and nova_2 and params.reasoning_effort == "high":
        unset = [name for name in _NOVA_2_UNSET_AT_HIGH_EFFORT if inference_config.pop(name, None) is not None]
        if unset:
            logger.warning(
                "Amazon Nova 2 Lite refuses %s with reasoning_effort 'high', so they were not sent.", ", ".join(unset)
            )

    if inference_config:
        result_kwargs["inferenceConfig"] = inference_config

    if params.response_format is not None and ergo:
        result_kwargs["outputConfig"] = _convert_response_format_to_output_config(params.response_format, "bedrock")

    if reasoning_enabled and gpt_oss:
        result_kwargs["additionalModelRequestFields"] = {
            **result_kwargs.get("additionalModelRequestFields", {}),
            "reasoning_effort": params.reasoning_effort,
        }
    elif reasoning_enabled and ergo:
        ergo_fields: dict[str, Any] = result_kwargs.get("additionalModelRequestFields", {})
        caller_reasoning = ergo_fields.get("reasoning")
        caller_reasoning = caller_reasoning if isinstance(caller_reasoning, dict) else {}
        # Ergo reasons by default and hands the reasoning back encrypted as `redactedContent`
        # unless a summary is asked for. AWS documents `reasoning.summary` for its OpenAI-shaped
        # models rather than for Ergo, so the default is set here instead of left to callers.
        # The caller's own keys, `summary` included, survive; the `reasoning_effort` parameter
        # wins on `effort`, since it is the documented way to set that level.
        merged_reasoning: dict[str, Any] = {**caller_reasoning, "effort": params.reasoning_effort}
        merged_reasoning.setdefault("summary", "auto")
        result_kwargs["additionalModelRequestFields"] = {**ergo_fields, "reasoning": merged_reasoning}
    elif reasoning_enabled and nova_2:
        result_kwargs["additionalModelRequestFields"] = {
            **result_kwargs.get("additionalModelRequestFields", {}),
            "reasoningConfig": {"type": "enabled", "maxReasoningEffort": params.reasoning_effort},
        }
    elif reasoning_enabled and grok:
        grok_fields: dict[str, Any] = result_kwargs.get("additionalModelRequestFields", {})
        caller_grok_reasoning = grok_fields.get("reasoning")
        caller_grok_reasoning = caller_grok_reasoning if isinstance(caller_grok_reasoning, dict) else {}
        result_kwargs["additionalModelRequestFields"] = {
            **grok_fields,
            "reasoning": {**caller_grok_reasoning, "effort": params.reasoning_effort},
        }
    elif reasoning_enabled:
        additional_fields: dict[str, Any] = result_kwargs.get("additionalModelRequestFields", {})
        reasoning_config: dict[str, Any] = {"type": "enabled"}
        if params.reasoning_effort in REASONING_EFFORT_TO_THINKING_BUDGETS:
            reasoning_config["budget_tokens"] = REASONING_EFFORT_TO_THINKING_BUDGETS[params.reasoning_effort]
        additional_fields["reasoning_config"] = reasoning_config
        result_kwargs["additionalModelRequestFields"] = additional_fields

    system_message, formatted_messages = _convert_messages(
        params.messages,
        cache_points=_supports_prompt_caching(params.model_id),
        cache_ttl=_is_anthropic_model(params.model_id),
        text_only_cache_points=ergo,
    )
    result_kwargs["messages"] = formatted_messages
    if "toolConfig" not in result_kwargs:
        replayed_tool_config = _replayed_tool_config(formatted_messages)
        if replayed_tool_config is not None:
            result_kwargs["toolConfig"] = replayed_tool_config
    if system_message:
        result_kwargs["system"] = system_message

    result_kwargs["modelId"] = params.model_id

    return result_kwargs


def _replayed_tool_config(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Declare the tools a conversation already called, for a request that declares none.

    Converse refuses a request whose messages hold toolUse or toolResult blocks without a
    `toolConfig` ("The toolConfig field must be defined when using toolUse and toolResult
    content blocks"), which is what an agent loop sends when it withholds its tools to make
    the model answer. Other providers accept that conversation as it is.
    """
    names = dict.fromkeys(
        block["toolUse"]["name"] for message in messages for block in message["content"] if "toolUse" in block
    )
    if not names:
        return None
    return _convert_tool_spec([{"type": "function", "function": {"name": name}} for name in names], tool_choice=None)


def _convert_tool_choice(tool_choice: str | dict[str, Any] | None, tool_names: set[str]) -> dict[str, Any] | None:
    """Translate an OpenAI `tool_choice` to a Converse `toolChoice`, or None for automatic selection.

    `"none"` has no Converse equivalent and is handled by the caller. AWS validates
    which native choice modes a given model supports.
    """
    if tool_choice is None or tool_choice == "auto":
        return None
    if tool_choice == "required":
        if not tool_names:
            msg = "tool_choice='required' requires at least one tool."
            raise InvalidRequestError(msg, provider_name="bedrock")
        return {"any": {}}
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        if (
            set(tool_choice) != {"type", "function"}
            or tool_choice.get("type") != "function"
            or not isinstance(function, dict)
            or set(function) != {"name"}
            or not isinstance(function["name"], str)
            or not function["name"]
        ):
            msg = "tool_choice must be a function choice containing only a nonempty function name."
            raise InvalidRequestError(msg, provider_name="bedrock")
        name = function["name"]
        if name not in tool_names:
            msg = f"tool_choice names '{name}', which is not present in tools."
            raise InvalidRequestError(msg, provider_name="bedrock")
        return {"tool": {"name": name}}
    msg = "tool_choice"
    raise UnsupportedParameterError(msg, "bedrock", "Use 'auto', 'none', 'required', or a named function choice.")


def _convert_tool_spec(tools: list[dict[str, Any]], tool_choice: str | dict[str, Any] | None) -> dict[str, Any]:
    """Convert tool specifications and supported explicit choices to Bedrock format."""
    tool_config: dict[str, Any] = {
        "tools": [
            {
                "toolSpec": {
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description") or " ",
                    "inputSchema": {"json": tool["function"].get("parameters") or {"type": "object", "properties": {}}},
                }
            }
            for tool in tools
        ]
    }
    converted_choice = _convert_tool_choice(tool_choice, {tool["function"]["name"] for tool in tools})
    if converted_choice is not None:
        tool_config["toolChoice"] = converted_choice
    return tool_config


SUPPORTED_IMAGE_FORMATS = {"png", "jpeg", "jpg", "gif", "webp"}


def _convert_images_for_bedrock(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert images from OpenAI format to AWS Bedrock format.

    OpenAI format: {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    Bedrock format: {"image": {"format": "png", "source": {"bytes": "..."}}}

    Raises:
        InvalidRequestError: If the image URL is not a base64 data URI, if the data URI
            is malformed, if the image format is unsupported, or if the base64 data is invalid.
    """
    converted_content: list[dict[str, Any]] = []
    for block in content:
        if block.get("type") == "image_url":
            url = block.get("image_url", {}).get("url", "")
            if not url.startswith("data:"):
                msg = (
                    f"URL-based images are not supported by Bedrock. Please provide a base64 data URI. Got: {url[:100]}"
                )
                raise InvalidRequestError(msg, provider_name="bedrock")

            # Parse data URI: data:image/png;base64,<data>
            mime_part = url[5:]  # Remove "data:"
            semi_idx = mime_part.find(";")
            if semi_idx == -1:
                msg = f"Malformed data URI: missing semicolon separator. Got: {url[:100]}"
                raise InvalidRequestError(msg, provider_name="bedrock")

            media_type = mime_part[:semi_idx]  # e.g., "image/png"
            # Extract format from media type (e.g., "png" from "image/png")
            image_format = media_type.split("/")[1] if "/" in media_type else media_type

            if image_format not in SUPPORTED_IMAGE_FORMATS:
                msg = f"Unsupported image format: '{image_format}'. Supported formats: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}"
                raise InvalidRequestError(msg, provider_name="bedrock")

            # Normalize jpg to jpeg for Bedrock
            if image_format == "jpg":
                image_format = "jpeg"

            # Extract base64 data after "base64,"
            if "base64," not in url:
                msg = f"Malformed data URI: missing 'base64,' marker. Got: {url[:100]}"
                raise InvalidRequestError(msg, provider_name="bedrock")
            base64_data = url.split("base64,")[1]

            try:
                decoded_bytes = base64.b64decode(base64_data)
            except Exception as e:
                msg = f"Invalid base64 image data: {e}"
                raise InvalidRequestError(msg, provider_name="bedrock") from e

            converted_content.append(
                {
                    "image": {
                        "format": image_format,
                        "source": {"bytes": decoded_bytes},
                    }
                }
            )
        elif block.get("type") == "text":
            converted_content.append({"text": block.get("text", "")})
        else:
            # Pass through other block types
            converted_content.append(block)
    return converted_content


def _convert_system_content(content: Any) -> list[dict[str, Any]]:
    """Convert a system message's string or text parts into Bedrock system text blocks."""
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    if not isinstance(content, list) or not content:
        msg = "System message content must be a nonempty string or a nonempty list of text parts."
        raise InvalidRequestError(msg, provider_name="bedrock")

    result = []
    for block in content:
        if not isinstance(block, dict):
            msg = "System message content parts must be text objects."
            raise InvalidRequestError(msg, provider_name="bedrock")
        if block.get("type") != "text":
            msg = "system content"
            raise UnsupportedParameterError(msg, "bedrock", "Converse system messages only accept text parts.")
        text = block.get("text")
        # Bedrock's SystemContentBlock.text has a minimum length of 1.
        if not isinstance(text, str) or not text:
            msg = "System message content text must be a nonempty string."
            raise InvalidRequestError(msg, provider_name="bedrock")
        result.append({"text": text})
    return result


def _convert_messages(
    messages: list[dict[str, Any]],
    *,
    cache_points: bool = False,
    cache_ttl: bool = False,
    text_only_cache_points: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert messages to AWS Bedrock format.

    Bedrock requires that consecutive tool results are merged into a single user message.
    This is necessary because Bedrock expects all toolResult blocks that correspond to
    tool calls from a single assistant message to be grouped together. Consecutive user
    messages are merged for the same reason: Bedrock rejects two user turns in a row.

    Every system message, wherever it appears, is hoisted into the system prompt in order,
    since Converse has no system role inside the conversation.

    With ``cache_points``, a message carrying a ``cache_control`` breakpoint is followed by a
    cachePoint block, which caches the prompt up to the end of that message. Only with
    ``cache_ttl`` does that block carry the TTL the breakpoint asked for. With
    ``text_only_cache_points``, a conversation cachePoint survives only directly after text in a
    user message (see `_drop_cache_points_not_after_user_text`).
    """
    system_message: list[dict[str, Any]] = []

    formatted_messages: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tool_results() -> None:
        """Flush accumulated tool results into a single user message."""
        if pending_tool_results:
            formatted_messages.append({"role": "user", "content": pending_tool_results.copy()})
            pending_tool_results.clear()

    for message in messages:
        cache_point = _cache_point(message, ttl=cache_ttl) if cache_points else None
        if message["role"] == "system":
            system_message.extend(_convert_system_content(message.get("content")))
            if cache_point:
                system_message.append(cache_point)
        elif message["role"] == "tool":
            tool_result_content = _convert_tool_result_content(message)
            if tool_result_content:
                pending_tool_results.append(tool_result_content)
                if cache_point:
                    pending_tool_results.append(cache_point)
        elif message["role"] == "assistant":
            flush_tool_results()
            bedrock_message = _convert_assistant(message)
            if bedrock_message:
                if cache_point:
                    bedrock_message["content"].append(cache_point)
                formatted_messages.append(bedrock_message)
        else:  # user messages
            flush_tool_results()
            content = message.get("content", "")
            if isinstance(content, list):
                # Multimodal content (text + images)
                converted_content = _convert_images_for_bedrock(content)
            else:
                # Simple text content
                converted_content = [{"text": content}]
            if cache_point:
                converted_content.append(cache_point)
            # Bedrock requires alternating roles, so a user turn landing straight after another
            # one extends it instead of starting a second. Reachable whenever a user message
            # follows a tool-result flush, as it does for an attachment carried out of a tool
            # result by the Anthropic Messages bridge.
            if formatted_messages and formatted_messages[-1]["role"] == "user":
                formatted_messages[-1]["content"].extend(converted_content)
            else:
                formatted_messages.append(
                    {
                        "role": message["role"],
                        "content": converted_content,
                    }
                )

    # Flush any remaining tool results at the end
    flush_tool_results()

    if cache_points:
        if text_only_cache_points:
            _drop_cache_points_not_after_user_text(formatted_messages)
        _settle_cache_points(system_message, formatted_messages)
    return system_message, formatted_messages


def _convert_tool_result_content(message: dict[str, Any]) -> dict[str, Any] | None:
    """Convert OpenAI tool result format to AWS Bedrock toolResult content block.

    Returns just the toolResult content block, not the full message.
    The caller is responsible for grouping these into a user message.
    """
    if message["role"] != "tool" or "content" not in message:
        return None

    tool_call_id = message.get("tool_call_id")
    if not tool_call_id:
        msg = "Tool result message must include tool_call_id"
        raise RuntimeError(msg)

    if isinstance(message["content"], list):
        content = _convert_images_for_bedrock(message["content"])
    else:
        try:
            content_json = json.loads(message["content"])
        except json.JSONDecodeError:
            content_json = None
        # A json block holds an object only; Converse refuses an array, a string or a number there.
        content = [{"json": content_json}] if isinstance(content_json, dict) else [{"text": message["content"]}]

    return {"toolResult": {"toolUseId": tool_call_id, "content": content}}


def _convert_assistant_content(content: Any) -> list[dict[str, Any]]:
    """Convert an assistant message's string or content parts into Bedrock text blocks.

    OpenAI lets assistant content be a list of ``text`` and ``refusal`` parts instead of a string.
    A refusal is what the model said, so it is replayed as text. Empty text is left out, since
    Converse refuses a blank text block. A shape that cannot be replayed is refused rather than
    dropped: the turn would leave the prompt without a word, and the user turns around it merge.

    Raises:
        InvalidRequestError: If the content is neither a string nor a list of parts, or a part's
            text is not a string.
        UnsupportedParameterError: If a part is neither text nor refusal.
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content else []
    if not isinstance(content, list):
        msg = "Assistant message content must be a string or a list of text and refusal parts."
        raise InvalidRequestError(msg, provider_name="bedrock")

    blocks = []
    for part in content:
        if not isinstance(part, dict):
            msg = "Assistant message content parts must be text or refusal objects."
            raise InvalidRequestError(msg, provider_name="bedrock")
        part_type = part.get("type")
        if part_type not in ("text", "refusal"):
            msg = "assistant content"
            raise UnsupportedParameterError(msg, "bedrock", "Assistant messages only accept text and refusal parts.")
        text = part.get(part_type)
        if not isinstance(text, str):
            msg = f"Assistant message {part_type} content must be a string."
            raise InvalidRequestError(msg, provider_name="bedrock")
        # Bedrock's ContentBlock.text has a minimum length of 1.
        if text:
            blocks.append({"text": text})
    return blocks


def _convert_assistant(message: dict[str, Any]) -> dict[str, Any] | None:
    """Convert OpenAI assistant format to AWS Bedrock format."""
    if message["role"] != "assistant":
        return None

    content = _convert_assistant_content(message.get("content"))

    # Chat Completions carries a refusal in its own field, beside the refusal parts the list form holds.
    refusal = message.get("refusal")
    if refusal is not None:
        if not isinstance(refusal, str):
            msg = "Assistant message refusal must be a string."
            raise InvalidRequestError(msg, provider_name="bedrock")
        if refusal:
            content.append({"text": refusal})

    if message.get("tool_calls"):
        for tool_call in message["tool_calls"]:
            if tool_call["type"] == "function":
                try:
                    input_json = json.loads(tool_call["function"]["arguments"])
                except json.JSONDecodeError:
                    input_json = tool_call["function"]["arguments"]

                content.append(
                    {
                        "toolUse": {
                            "toolUseId": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "input": input_json,
                        }
                    }
                )

    return {"role": "assistant", "content": content} if content else None


def _cache_writes_by_ttl(cache_details: list[dict[str, Any]] | None) -> CacheCreationTokenDetails | None:
    if not cache_details:
        return None
    written = {"5m": 0, "1h": 0}
    for entry in cache_details:
        if entry["ttl"] not in written:
            # No field to report it in, and a partial split would hide those writes.
            return None
        written[entry["ttl"]] += entry["inputTokens"]
    return CacheCreationTokenDetails(ephemeral_5m_input_tokens=written["5m"], ephemeral_1h_input_tokens=written["1h"])


def _extract_usage(usage_data: dict[str, Any]) -> CompletionUsage:
    """Extract usage from a Bedrock response, including cache reads and writes.

    Bedrock's TokenUsage reports ``inputTokens`` *excluding* cached tokens;
    ``cacheReadInputTokens`` and ``cacheWriteInputTokens`` are additive.
    This applies to all models that support prompt caching on Bedrock
    (Anthropic Claude and Amazon Nova families). ``cacheDetails`` splits the
    writes by time-to-live, which decides their price.

    Reference: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_TokenUsage.html
    """
    cache_read = usage_data.get("cacheReadInputTokens")
    cache_write = usage_data.get("cacheWriteInputTokens")
    input_tokens = usage_data.get("inputTokens", 0)
    prompt_tokens = input_tokens + (cache_read or 0) + (cache_write or 0)
    output_tokens = usage_data.get("outputTokens", 0)
    details = None
    if cache_read is not None or cache_write is not None:
        details = PromptTokensDetails(
            cached_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_creation_token_details=_cache_writes_by_ttl(usage_data.get("cacheDetails")),
        )
    return CompletionUsage(
        completion_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        total_tokens=prompt_tokens + output_tokens,
        prompt_tokens_details=details,
    )


def _response_id(response: dict[str, Any]) -> str:
    """Return the id of a Converse response, whose body carries none: AWS's request id, as Pegasus uses."""
    return response.get("ResponseMetadata", {}).get("RequestId") or f"chatcmpl-{uuid4().hex}"


def _convert_response(response: dict[str, Any]) -> ChatCompletion:
    """Convert AWS Bedrock response to OpenAI format directly."""
    response_id = _response_id(response)
    created = int(time())
    choices_out: list[Choice] = []
    usage: CompletionUsage | None = None

    reasoning_content: str | None = None
    content_parts: list[str] = []
    tool_calls_list: list[dict[str, Any]] = []

    for content_block in response["output"]["message"]["content"]:
        if "text" in content_block:
            content_parts.append(content_block["text"])
        elif "reasoningContent" in content_block:
            reasoning_text = content_block["reasoningContent"].get("reasoningText", {}).get("text", "")
            if reasoning_content is None:
                reasoning_content = reasoning_text
            else:
                reasoning_content += reasoning_text
        elif "toolUse" in content_block:
            tool = content_block["toolUse"]
            tool_calls_list.append(
                {
                    "id": tool["toolUseId"],
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "arguments": json.dumps(tool["input"]),
                    },
                }
            )

    if (
        response.get("stopReason") == "tool_use"
        and len(tool_calls_list) == 1
        and tool_calls_list[0]["function"]["name"] == _STRUCTURED_OUTPUT_TOOL_NAME
    ):
        # A `response_format` request was emulated via a forced synthetic tool call
        # (see `_convert_params`). Unwrap its input back into `message.content` so it
        # flows through the same auto-`.parsed` handling as every other provider.
        message = ChatCompletionMessage(
            role="assistant",
            content=tool_calls_list[0]["function"]["arguments"],
            reasoning=Reasoning(content=reasoning_content) if reasoning_content else None,
            tool_calls=None,
        )
        choices_out.append(Choice(index=0, finish_reason="stop", message=message))

        if "usage" in response:
            usage = _extract_usage(response["usage"])

        return ChatCompletion(
            id=response_id,
            model=response.get("model", ""),
            created=created,
            object="chat.completion",
            choices=choices_out,
            usage=usage,
        )

    if response.get("stopReason") == "tool_use" and tool_calls_list:
        # The model's own text belongs in its turn, alongside the tool calls it made. Converse
        # returns it as a separate text block in the same message, and the streaming converter
        # already forwards those deltas, so dropping it here made the two paths disagree.
        message = ChatCompletionMessage(
            role="assistant",
            content="".join(content_parts) or None,
            reasoning=Reasoning(content=reasoning_content) if reasoning_content else None,
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id=tc["id"],
                    type="function",
                    function=Function(
                        name=tc["function"]["name"],
                        arguments=tc["function"]["arguments"],
                    ),
                )
                for tc in tool_calls_list
            ],
        )
        choices_out.append(Choice(index=0, finish_reason="tool_calls", message=message))

        if "usage" in response:
            usage = _extract_usage(response["usage"])

        return ChatCompletion(
            id=response_id,
            model=response.get("model", ""),
            created=created,
            object="chat.completion",
            choices=choices_out,
            usage=usage,
        )

    content = "".join(content_parts)
    finish_reason = _map_stop_reason(response.get("stopReason"))

    message = ChatCompletionMessage(
        role="assistant",
        content=content,
        reasoning=Reasoning(content=reasoning_content) if reasoning_content else None,
        tool_calls=None,
    )

    choices_out.append(
        Choice(
            index=0,
            finish_reason=finish_reason,
            message=message,
        )
    )

    if "usage" in response:
        usage = _extract_usage(response["usage"])

    return ChatCompletion(
        id=response_id,
        model=response.get("model", ""),
        created=created,
        object="chat.completion",
        choices=choices_out,
        usage=usage,
    )


def _create_openai_chunk_from_aws_chunk(
    chunk: dict[str, Any],
    model: str,
    tool_index_map: dict[int, int] | None = None,
    response_id: str | None = None,
    created: int | None = None,
) -> ChatCompletionChunk | None:
    """Create an OpenAI ChatCompletionChunk from an AWS Bedrock chunk.

    Args:
        chunk: The AWS Bedrock streaming chunk
        model: The model identifier
        tool_index_map: Optional mapping from contentBlockIndex to tool call index (0-based).
                       This should be passed in and maintained by the caller for multi-turn streaming.
        response_id: The id every chunk of the stream shares. AWS puts none in the chunks.
        created: The creation time every chunk of the stream shares.
    """
    if response_id is None:
        response_id = f"chatcmpl-{uuid4().hex}"
    if created is None:
        created = int(time())
    if tool_index_map is None:
        tool_index_map = {}

    content: str | None = None
    reasoning_content: str | None = None
    finish_reason: _FinishReason | None = None
    tool_call: ChoiceDeltaToolCall | None = None

    if "contentBlockStart" in chunk:
        block_start = chunk["contentBlockStart"]
        block = block_start.get("start", {})
        block_index = block_start.get("contentBlockIndex", 0)
        if "reasoningContent" in block:
            reasoning_content = ""
        elif "toolUse" in block:
            tool_use = block["toolUse"]
            tool_idx = len(tool_index_map)
            tool_index_map[block_index] = tool_idx
            tool_call = ChoiceDeltaToolCall(
                index=tool_idx,
                id=tool_use.get("toolUseId", ""),
                type="function",
                function=ChoiceDeltaToolCallFunction(
                    name=tool_use.get("name", ""),
                    arguments="",
                ),
            )
        else:
            content = ""
    elif "contentBlockDelta" in chunk:
        block_delta = chunk["contentBlockDelta"]
        delta = block_delta.get("delta", {})
        block_index = block_delta.get("contentBlockIndex", 0)
        if "text" in delta:
            content = delta["text"]
        elif "reasoningContent" in delta:
            reasoning_content = delta["reasoningContent"].get("text", "")
        elif "toolUse" in delta:
            tool_use = delta["toolUse"]
            tool_idx = tool_index_map.get(block_index, 0)
            # As OpenAI streams a call: the id and name come once, on its first delta.
            tool_call = ChoiceDeltaToolCall(
                index=tool_idx,
                function=ChoiceDeltaToolCallFunction(arguments=tool_use.get("input", "")),
            )
    elif "messageStop" in chunk:
        finish_reason = _map_stop_reason(chunk["messageStop"]["stopReason"])
    elif "messageStart" in chunk:
        content = ""
    elif "metadata" in chunk:
        # The usage report gets a chunk of its own with no choices, as OpenAI's
        # ``stream_options.include_usage`` chunk does, so consumers do not read it as content.
        usage_data = chunk["metadata"].get("usage")
        return ChatCompletionChunk(
            id=response_id,
            choices=[],
            model=model,
            created=created,
            object="chat.completion.chunk",
            usage=_extract_usage(usage_data) if usage_data else None,
        )
    else:
        return None

    delta_dict: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        delta_dict["content"] = content
    if reasoning_content is not None:
        delta_dict["reasoning"] = {"content": reasoning_content}

    delta = ChoiceDelta(**delta_dict)
    if tool_call is not None:
        delta.tool_calls = [tool_call]

    choice = ChunkChoice(delta=delta, finish_reason=finish_reason, index=0)
    return ChatCompletionChunk(
        id=response_id,
        choices=[choice],
        model=model,
        created=created,
        object="chat.completion.chunk",
    )


def _create_openai_embedding_response_from_aws(
    embedding_data: list[dict[str, Any]], model: str, total_tokens: int
) -> CreateEmbeddingResponse:
    """Convert AWS Bedrock embedding response to OpenAI CreateEmbeddingResponse format."""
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


_BEDROCK_TO_OPENAI_STATUS_MAP: dict[str, str] = {
    "Submitted": "validating",
    "Validating": "validating",
    "Scheduled": "validating",
    "InProgress": "in_progress",
    "Completed": "completed",
    "PartiallyCompleted": "completed",
    "Failed": "failed",
    "Stopping": "cancelling",
    "Stopped": "cancelled",
    "Expired": "expired",
}


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    """Parse an S3 URI into (bucket, key).

    Args:
        s3_uri: An S3 URI in the form ``s3://bucket/key``.

    Returns:
        A tuple of (bucket_name, object_key).

    Raises:
        InvalidRequestError: If the URI is not a valid ``s3://`` URI.
    """
    if not s3_uri.startswith("s3://"):
        msg = f"Expected an S3 URI starting with 's3://', got: {s3_uri}"
        raise InvalidRequestError(msg, provider_name="bedrock")

    without_scheme = s3_uri[len("s3://") :]
    slash_idx = without_scheme.find("/")
    if slash_idx == -1:
        msg = f"S3 URI must include a key after the bucket name: {s3_uri}"
        raise InvalidRequestError(msg, provider_name="bedrock")

    bucket = without_scheme[:slash_idx]
    key = without_scheme[slash_idx + 1 :]
    if not bucket or not key:
        msg = f"S3 URI has an empty bucket or key: {s3_uri}"
        raise InvalidRequestError(msg, provider_name="bedrock")

    return bucket, key


def _convert_bedrock_job_to_openai_batch(job: dict[str, Any]) -> Batch:
    """Convert a Bedrock ``GetModelInvocationJob`` response to an OpenAI ``Batch``.

    The *job* dict is the raw response from ``get_model_invocation_job`` or a
    summary dict from ``list_model_invocation_jobs``.
    """
    status_str = job.get("status", "")
    openai_status = _BEDROCK_TO_OPENAI_STATUS_MAP.get(status_str)
    if openai_status is None:
        logger.warning("Unknown Bedrock batch status: %s, defaulting to 'in_progress'", status_str)
        openai_status = "in_progress"

    total = job.get("totalRecordCount", 0) or 0
    succeeded = job.get("successRecordCount", 0) or 0
    failed = job.get("errorRecordCount", 0) or 0
    request_counts = BatchRequestCounts(
        total=total,
        completed=succeeded,
        failed=failed,
    )

    submit_time = job.get("submitTime")
    created_at = int(submit_time.timestamp()) if submit_time else 0

    job_arn = job.get("jobArn", "")
    job_name = job.get("jobName", "")
    metadata: dict[str, str] | None = {"jobName": job_name} if job_name else None

    return Batch(
        id=job_arn,
        object="batch",
        endpoint="/v1/chat/completions",
        status=cast("Any", openai_status),
        created_at=created_at,
        completion_window="24h",
        request_counts=request_counts,
        input_file_id=job.get("inputDataConfig", {}).get("s3InputDataConfig", {}).get("s3Uri", ""),
        output_file_id=job.get("outputDataConfig", {}).get("s3OutputDataConfig", {}).get("s3Uri"),
        error_file_id=None,
        metadata=metadata,
    )


def _convert_bedrock_batch_output_to_result(output_lines: list[str]) -> BatchResult:
    """Parse Bedrock batch output JSONL lines into a ``BatchResult``.

    Each output line from a Converse-format batch job is a JSON object with
    ``recordId`` and ``modelOutput`` (on success) or ``error`` (on failure).
    """
    results: list[BatchResultItem] = []
    for line in output_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            continue

        record_id = record.get("recordId", "")
        item = BatchResultItem(custom_id=record_id)

        if "error" in record:
            err = record["error"]
            item.error = BatchResultError(
                code=err.get("errorCode", "unknown"),
                message=err.get("errorMessage", "Unknown error"),
            )
        elif "modelOutput" in record:
            try:
                item.result = _convert_response(record["modelOutput"])
            except Exception as exc:
                item.error = BatchResultError(
                    code="parse_error",
                    message=f"Failed to parse model output: {exc}",
                )
        else:
            item.error = BatchResultError(
                code="unknown",
                message="Record contains neither modelOutput nor error",
            )

        results.append(item)

    return BatchResult(results=results)
