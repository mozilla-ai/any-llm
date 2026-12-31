import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, cast

from anthropic import transform_schema
from anthropic.lib.streaming import MessageStreamEvent
from anthropic.types import (
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    Message,
    MessageDeltaEvent,
    MessageStopEvent,
    RawMessageStreamEvent,
    Usage,
)
from anthropic.types.model_info import ModelInfo as AnthropicModelInfo
from pydantic import BaseModel

from any_llm.exceptions import ProviderError, UnsupportedParameterError
from any_llm.logging import logger
from any_llm.types.completion import (
    CacheCreationTokenDetails,
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageToolCall,
    Choice,
    CompletionParams,
    CompletionUsage,
    Function,
    PromptTokensDetails,
    Reasoning,
    ServerToolUsage,
)
from any_llm.types.model import Model
from any_llm.utils.messages_compat import sampling_params_in_extra_body
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type
from any_llm.utils.token_limit import resolve_output_token_limit

DEFAULT_MAX_TOKENS = 8192
# Content block types that map onto Chat Completions fields. Any other type (server tool
# invocations and results) is kept whole under ``extra_content["anthropic"]["content_blocks"]``.
_CHAT_COMPLETION_BLOCK_TYPES = frozenset({"text", "tool_use", "thinking", "redacted_thinking"})
_ANTHROPIC_CONTENT_FILTER_REFUSAL = "Response blocked by Anthropic content filtering."
# OpenAI has no counterpart for the "stop_sequence" and "pause_turn" stop reasons, so those
# fall through to the "stop" default. "refusal" (a safety stop) and
# "model_context_window_exceeded" (the model ran out of context rather than out of max_tokens)
# do have one, and without it a refused or truncated answer looks like a normal completion.
# See https://docs.claude.com/en/docs/build-with-claude/handling-stop-reasons
ANTHROPIC_STOP_REASON_TO_FINISH_REASON: dict[str, Literal["stop", "length", "tool_calls", "content_filter"]] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}
# Stop reasons that mean the reply must be discarded, so Chat Completions raises instead of
# picking a finish_reason. Matched as strings: anthropic releases before 2.24.0 do not type them.
ANTHROPIC_STOP_REASON_ERRORS = {
    "schema_enforcement_failed": (
        "The model's output didn't match the schema of the output format or strict tool. "
        "Discard the response, and don't run its tool calls."
    ),
}
REASONING_EFFORT_TO_ANTHROPIC_EFFORT = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}
# Claude models released before Opus 4.6 / Sonnet 4.6 reject adaptive thinking and take
# manual extended thinking (`budget_tokens`) instead; Sonnet 4.5 and Haiku 4.5 also reject
# `effort`. Newer models are the default, so only this closed list needs maintaining.
# https://platform.claude.com/docs/en/build-with-claude/extended-thinking
_BUDGET_THINKING_MODEL_PREFIXES = (
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-5",
    "claude-opus-4-2025",
    "claude-opus-4@",
    "claude-sonnet-4-0",
    "claude-sonnet-4-5",
    "claude-sonnet-4-2025",
    "claude-sonnet-4@",
    "claude-haiku-4-5",
)
REASONING_EFFORT_TO_THINKING_BUDGETS = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 24576,
    "xhigh": 32768,
    "max": 32768,
}
# Anthropic's minimum `budget_tokens`, also kept free below max_tokens for the answer.
_MIN_THINKING_BUDGET = 1024
# Of the budget-thinking models, only Opus 4.5 also takes `effort`, and only up to `high`.
_BUDGET_THINKING_EFFORT_MODEL_PREFIX = "claude-opus-4-5"
_BUDGET_THINKING_EFFORTS = ("low", "medium", "high")

_JSON_SCHEMA_MAPPING_KEYWORDS = frozenset(
    {
        "$defs",
        "dependencies",
        "dependentSchemas",
        "patternProperties",
        "properties",
    }
)
_JSON_SCHEMA_COMPOSITION_KEYWORDS = ("anyOf", "oneOf", "allOf")
_JSON_SCHEMA_SEQUENCE_KEYWORDS = frozenset((*_JSON_SCHEMA_COMPOSITION_KEYWORDS, "prefixItems"))
_JSON_SCHEMA_VALUE_KEYWORDS = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "contentSchema",
        "else",
        "if",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_JSON_SCHEMA_TYPE_SPECIFIC_KEYWORDS: dict[str, frozenset[str]] = {
    "object": frozenset(
        {"properties", "additionalProperties", "required", "patternProperties", "minProperties", "maxProperties"}
    ),
    "array": frozenset({"items", "minItems", "maxItems", "uniqueItems", "contains"}),
    "string": frozenset({"format", "pattern", "minLength", "maxLength"}),
    "integer": frozenset({"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}),
    "number": frozenset({"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}),
    "boolean": frozenset(),
    "null": frozenset(),
}


def _refusal_stop_details(value: object) -> dict[str, Any] | None:
    """Return typed Anthropic refusal details when the installed SDK exposes them."""
    stop_details = getattr(value, "stop_details", None)
    if isinstance(stop_details, BaseModel):
        return stop_details.model_dump(mode="json", exclude_none=True)
    return None


def _is_tool_call(message: dict[str, Any]) -> bool:
    """Check if the message is a tool call message."""
    return message["role"] == "assistant" and message.get("tool_calls") is not None


def _extract_anthropic_thinking_signature(message: dict[str, Any]) -> str | None:
    """Extract the encrypted thinking signature stored on a message's extra_content, if any."""
    extra_content = message.get("extra_content")
    if isinstance(extra_content, dict) and isinstance(anthropic_extra := extra_content.get("anthropic"), dict):
        signature = anthropic_extra.get("signature")
        if isinstance(signature, str):
            return signature
    return None


def _extract_reasoning_text(message: dict[str, Any]) -> str:
    """Extract the plain-text reasoning content from a message, regardless of its shape.

    ``reasoning`` may be a plain string (the OpenAI-wire-compatible serialized form) or a
    ``{"content": str}`` dict, depending on how the caller constructed the message.
    ``reasoning_content`` is the wire spelling, which is what arrives on a message replayed
    from a backend that reports reasoning there and on one built by the Messages bridge.
    """
    reasoning = message.get("reasoning")
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, dict) and isinstance(content := reasoning.get("content"), str):
        return content
    if isinstance(reasoning_content := message.get("reasoning_content"), str):
        return reasoning_content
    return ""


def _build_anthropic_thinking_block(message: dict[str, Any]) -> dict[str, Any] | None:
    """Reconstruct an Anthropic ``thinking`` content block for replay across turns.

    When extended thinking is enabled, Anthropic requires the ``thinking`` block (including
    its encrypted ``signature``) to be passed back unmodified on subsequent turns, e.g.
    alongside tool results. Without it, the model loses its original reasoning trace, which
    can lead to degraded or repeated reasoning. See
    https://docs.claude.com/en/docs/build-with-claude/extended-thinking#preserving-thinking-blocks
    """
    signature = _extract_anthropic_thinking_signature(message)
    if signature is None:
        return None
    return {"type": "thinking", "thinking": _extract_reasoning_text(message), "signature": signature}


def _build_anthropic_thinking_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Reconstruct the Anthropic ``thinking`` and ``redacted_thinking`` blocks of a turn for replay.

    A turn can hold several of these blocks in a row (Claude 5.5 and later put each progress
    update in a block of its own), and Anthropic rejects a turn that drops or merges any of
    them, so the blocks kept in ``thinking_blocks`` are replayed as they are. A message that
    only carries ``signature`` is replayed as one block.
    """
    extra_content = message.get("extra_content")
    anthropic_extra = extra_content.get("anthropic") if isinstance(extra_content, dict) else None
    if isinstance(anthropic_extra, dict) and isinstance(blocks := anthropic_extra.get("thinking_blocks"), list):
        return [dict(block) for block in blocks if isinstance(block, dict)]
    thinking_block = _build_anthropic_thinking_block(message)
    return [thinking_block] if thinking_block else []


def _block_order_if_needed(order: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Return ``order`` unless the turn already is thinking, then text, then tool calls.

    A Chat Completions message holds its text and tool calls apart, so any other order is lost
    unless it is stored next to them.
    """
    ranks = [("thinking", "text", "tool_use").index(entry["type"]) for entry in order]
    return order if ranks != sorted(ranks) else None


def _is_text_part(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)


def _text_parts(content: Any) -> list[dict[str, Any]]:
    """The text blocks of an assistant message's content, whether a string or a list of parts.

    List parts are kept whole, so fields such as ``cache_control`` stay on their text.
    """
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return [dict(block) for block in content or [] if _is_text_part(block)]


def _text_digest(text: str) -> str:
    """Fingerprint of a turn's text, stored with ``block_order`` to tell whether the caller edited it."""
    return hashlib.sha256(text.encode()).hexdigest()


def _arrange_assistant_blocks(
    message: dict[str, Any],
    text_parts: list[dict[str, Any]],
    thinking_blocks: list[dict[str, Any]],
    tool_blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Put the thinking, text and tool_use blocks of a turn back in the order Claude produced them.

    Anthropic rejects a turn whose thinking blocks moved. Without a usable stored order the blocks
    are sent as thinking, text, tool calls. The caller may have edited the message, so the current
    text and tool calls are always sent once, whatever the stored order says.
    """
    # Whitespace-only parts still count when the text is matched against the stored order, and
    # are left out of what is sent, since Anthropic rejects a text block that is only whitespace.
    text = "".join(part["text"] for part in text_parts)
    sent_parts = [part for part in text_parts if part["text"].strip()]
    default = [*thinking_blocks, *sent_parts, *tool_blocks]

    extra_content = message.get("extra_content")
    anthropic_extra = extra_content.get("anthropic") if isinstance(extra_content, dict) else None
    order = anthropic_extra.get("block_order") if isinstance(anthropic_extra, dict) else None
    if not isinstance(order, list) or not all(isinstance(entry, dict) for entry in order):
        return default
    lengths = [entry.get("length") for entry in order if entry.get("type") == "text"]
    if (
        sum(entry.get("type") == "thinking" for entry in order) != len(thinking_blocks)
        or not all(isinstance(length, int) and length > 0 for length in lengths)
        or (text and not lengths)
    ):
        return default

    # Text goes back where Claude wrote it only while it is unchanged. Plain text is split at the
    # original boundaries. Parts with fields of their own, such as cache_control, are never split,
    # so they keep their places only when they match the original blocks one for one. Otherwise
    # all the text goes in the first text position.
    unchanged = (
        sum(lengths) == len(text)
        and isinstance(anthropic_extra, dict)
        and anthropic_extra.get("text_sha256") == _text_digest(text)
    )
    if unchanged and all(part.keys() == {"type", "text"} for part in text_parts):
        pieces = []
        for length in lengths:
            piece, text = text[:length], text[length:]
            # Anthropic rejects a text block that is only whitespace.
            pieces.append([{"type": "text", "text": piece}] if piece.strip() else [])
    elif unchanged and [len(part["text"]) for part in text_parts] == lengths:
        pieces = [[part] if part["text"].strip() else [] for part in text_parts]
    else:
        pieces = [sent_parts, *([] for _ in lengths[1:])]
    remaining_thinking = list(thinking_blocks)
    remaining_tools = list(tool_blocks)
    blocks: list[dict[str, Any]] = []
    for entry in order:
        if entry.get("type") == "thinking":
            blocks.append(remaining_thinking.pop(0))
        elif entry.get("type") == "text":
            blocks.extend(pieces.pop(0))
        elif tool_block := next((tool for tool in remaining_tools if tool["id"] == entry.get("id")), None):
            remaining_tools.remove(tool_block)
            blocks.append(tool_block)
    return [*blocks, *remaining_tools]


def _convert_content_for_anthropic(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert content blocks from OpenAI format to Anthropic format.
    - Parse the "content" field block by block
    - Convert image_url blocks to Anthropic image format
    - Convert file blocks (PDFs) to Anthropic document format
    """
    converted_content = []
    for block in content:
        if block.get("type") == "image_url":
            converted_block: dict[str, Any] = {"type": "image"}
            url = block.get("image_url", {}).get("url", "")
            if url[:5] == "data:":
                mime_part = url[5:]
                semi_idx = mime_part.find(";")
                media_type = mime_part[:semi_idx] if semi_idx != -1 else mime_part
                converted_block["source"] = {
                    "type": "base64",
                    "media_type": media_type,
                    "data": url.split("base64,")[1],
                }
            else:
                converted_block["source"] = {"type": "url", "url": url}
            converted_content.append(converted_block)
        elif block.get("type") == "file":
            file_data = block.get("file", {}).get("file_data", "")
            converted_block = {"type": "document"}
            if file_data[:5] == "data:":
                mime_part = file_data[5:]
                semi_idx = mime_part.find(";")
                media_type = mime_part[:semi_idx] if semi_idx != -1 else mime_part
                converted_block["source"] = {
                    "type": "base64",
                    "media_type": media_type,
                    "data": file_data.split("base64,")[1],
                }
            else:
                converted_block["source"] = {"type": "url", "url": file_data}
            converted_content.append(converted_block)
        else:
            converted_content.append(block)
    return converted_content


def _append_system_content(
    system: str | list[dict[str, Any]] | None, content: str | list[dict[str, Any]]
) -> str | list[dict[str, Any]]:
    """Add one system message's content to the system prompt built so far.

    Strings are joined with a newline. Once either side is a list of text blocks, the prompt becomes a
    list of blocks so that each block, and any field it carries such as ``cache_control``, is kept.
    """
    if system is None:
        return content
    if isinstance(system, str) and isinstance(content, str):
        return f"{system}\n{content}"

    def as_blocks(value: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
        if isinstance(value, str):
            # Anthropic rejects a system text block with empty text.
            return [{"type": "text", "text": value}] if value else []
        return list(value)

    return as_blocks(system) + as_blocks(content)


def _convert_messages_for_anthropic(
    messages: list[dict[str, Any]],
) -> tuple[str | list[dict[str, Any]] | None, list[dict[str, Any]]]:
    """Convert messages to Anthropic format.

    - Extract messages with `role=system` or `role=developer` into the system prompt.
    - Replace `role=tool` with `role=user`, according to examples in https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/.
    - Handle multiple tool calls in a single assistant message.
    - Merge consecutive tool results into a single user message.
    """
    system_message: str | list[dict[str, Any]] | None = None
    filtered_messages: list[dict[str, Any]] = []

    for message in messages:
        if message["role"] in ("system", "developer"):
            # OpenAI's developer role is the same instruction channel as system.
            system_message = _append_system_content(system_message, message["content"])
        else:
            # Handle messages inside agent loop.
            # See https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview#tool-use-examples
            if _is_tool_call(message):
                # Convert ALL tool calls from the assistant message
                tool_blocks = [
                    {
                        "type": "tool_use",
                        "id": tool_call["id"],
                        "name": tool_call["function"]["name"],
                        "input": json.loads(tool_call["function"]["arguments"] or "{}"),
                    }
                    for tool_call in message["tool_calls"]
                ]
                message = {
                    "role": "assistant",
                    "content": _arrange_assistant_blocks(
                        message,
                        _text_parts(message.get("content")),
                        _build_anthropic_thinking_blocks(message),
                        tool_blocks,
                    ),
                }
            elif message["role"] == "tool":
                # Use tool_call_id from the message itself
                tool_use_id = message.get("tool_call_id", "")
                tool_result = {"type": "tool_result", "tool_use_id": tool_use_id, "content": message["content"]}

                # Check if the previous message is already a user message with tool_results
                # If so, merge this tool_result into it
                if (
                    filtered_messages
                    and filtered_messages[-1]["role"] == "user"
                    and isinstance(filtered_messages[-1]["content"], list)
                    and filtered_messages[-1]["content"]
                    and filtered_messages[-1]["content"][0].get("type") == "tool_result"
                ):
                    filtered_messages[-1]["content"].append(tool_result)
                    continue

                message = {
                    "role": "user",
                    "content": [tool_result],
                }
            elif message["role"] == "assistant" and (thinking_blocks := _build_anthropic_thinking_blocks(message)):
                # existing_content may be None (a reasoning-only turn with no text/tool_calls),
                # a plain string, or a list of content blocks.
                existing_content = message.get("content")
                # Text parts go where Claude wrote them; other parts, such as images, follow the turn.
                content_blocks = _arrange_assistant_blocks(message, _text_parts(existing_content), thinking_blocks, [])
                if isinstance(existing_content, list):
                    content_blocks.extend(block for block in existing_content if not _is_text_part(block))
                message = {
                    "role": "assistant",
                    "content": content_blocks,
                }

            content = message.get("content", "")
            if isinstance(content, list):
                content = _convert_content_for_anthropic(content)

            # Only keep Anthropic-compatible fields (strips OpenAI-specific fields like 'refusal')
            filtered_messages.append({"role": message["role"], "content": content})

    return system_message, filtered_messages


@dataclass
class _StreamBlockState:
    """A content block of an Anthropic stream."""

    type: str
    provider_block: dict[str, Any] | None = None
    partial_json: list[str] = field(default_factory=list)
    thinking_block: dict[str, Any] | None = None
    # The block's entry in ``block_order``, or None if it is not sent back.
    order_entry: dict[str, Any] | None = None
    text: str = ""


def _create_openai_chunk_from_anthropic_chunk(
    chunk: RawMessageStreamEvent | MessageStreamEvent,
    model_id: str,
    open_blocks: dict[int, _StreamBlockState] | None = None,
) -> ChatCompletionChunk:
    """Convert Anthropic streaming chunk to OpenAI ChatCompletionChunk format.

    ``open_blocks`` must be shared by every chunk of one stream: a delta or stop event only
    carries the index of its block, so the block's type comes from its start event.
    """
    chunk_dict = {
        "id": f"chatcmpl-{hash(str(chunk))}",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": model_id,
        "choices": [],
        "usage": None,
    }

    delta = _convert_content_block_event(chunk, open_blocks)
    finish_reason = None

    if isinstance(chunk, MessageDeltaEvent):
        stop_reason = chunk.delta.stop_reason
        _raise_for_failed_stop_reason(stop_reason)
        finish_reason = (
            ANTHROPIC_STOP_REASON_TO_FINISH_REASON.get(stop_reason, "stop") if stop_reason is not None else None
        )
        if finish_reason == "content_filter":
            delta = {"refusal": _ANTHROPIC_CONTENT_FILTER_REFUSAL}
        anthropic_extra: dict[str, Any] = {}
        if stop_details := _refusal_stop_details(chunk.delta):
            anthropic_extra["stop_details"] = stop_details
        states = [state for _, state in sorted((open_blocks or {}).items())]
        order = [state.order_entry for state in states if state.order_entry]
        if stop_reason is not None and (block_order := _block_order_if_needed(order)):
            anthropic_extra["block_order"] = block_order
            anthropic_extra["text_sha256"] = _text_digest("".join(state.text for state in states))
        if anthropic_extra:
            delta["extra_content"] = {"anthropic": anthropic_extra}

    elif isinstance(chunk, MessageStopEvent):
        # The SDK stream helper attaches its accumulated snapshot, which keeps the inference_geo
        # and service_tier from message_start; the final message_delta usage has neither.
        if hasattr(chunk, "message") and chunk.message.usage:
            chunk_dict["usage"] = _convert_usage(chunk.message.usage)
            chunk_dict["service_tier"] = chunk.message.usage.service_tier
        # The stop event carries no delta or finish_reason, only usage. Leave choices
        # empty so it matches the trailing usage-only chunk OpenAI-compatible providers emit.
        return ChatCompletionChunk.model_validate(chunk_dict)

    choice = {
        "index": 0,
        "delta": delta,
        "finish_reason": finish_reason,
        "logprobs": None,
    }

    chunk_dict["choices"] = [choice]

    return ChatCompletionChunk.model_validate(chunk_dict)


def _close_provider_block(state: _StreamBlockState) -> dict[str, Any]:
    """Return the finished provider block, with its streamed input decoded the way a non-streaming response has it."""
    block = state.provider_block or {}
    if state.partial_json:
        try:
            block["input"] = json.loads("".join(state.partial_json))
        except json.JSONDecodeError:
            logger.debug("Keeping the start input of Anthropic %s block: streamed input is not JSON.", state.type)
    return block


def _convert_content_block_event(
    chunk: RawMessageStreamEvent | MessageStreamEvent,
    open_blocks: dict[int, _StreamBlockState] | None = None,
) -> dict[str, Any]:
    """Convert content-bearing stream events to an OpenAI delta payload.

    Blocks with no Chat Completions equivalent are emitted once, whole, on their stop event as a
    one-item ``content_blocks`` list, so accumulating the stream gives the non-streaming shape.
    """
    payload: dict[str, Any] = {}
    if open_blocks is None:
        open_blocks = {}

    if isinstance(chunk, ContentBlockStartEvent):
        state = _StreamBlockState(type=chunk.content_block.type)
        open_blocks[chunk.index] = state
        if chunk.content_block.type == "text":
            payload = {"content": ""}
        elif chunk.content_block.type == "tool_use":
            state.order_entry = {"type": "tool_use", "id": chunk.content_block.id}
            payload = {
                "tool_calls": [
                    {
                        "index": chunk.index,
                        "id": chunk.content_block.id,
                        "type": "function",
                        "function": {"name": chunk.content_block.name, "arguments": ""},
                    }
                ]
            }
        elif chunk.content_block.type == "thinking":
            state.thinking_block = {"type": "thinking", "thinking": "", "signature": ""}
            payload = {"reasoning": {"content": ""}}
        elif chunk.content_block.type == "redacted_thinking":
            state.thinking_block = chunk.content_block.model_dump(mode="json", exclude_none=True)
            state.order_entry = {"type": "thinking"}
        elif chunk.content_block.type not in _CHAT_COMPLETION_BLOCK_TYPES:
            state.provider_block = chunk.content_block.model_dump(mode="json", exclude_none=True)

    elif isinstance(chunk, ContentBlockDeltaEvent):
        open_block = open_blocks.get(chunk.index)
        if open_block is not None and open_block.provider_block is not None:
            if chunk.delta.type == "input_json_delta":
                open_block.partial_json.append(chunk.delta.partial_json)
        elif chunk.delta.type == "text_delta":
            if open_block is not None and chunk.delta.text:
                open_block.order_entry = open_block.order_entry or {"type": "text", "length": 0}
                open_block.order_entry["length"] += len(chunk.delta.text)
                open_block.text += chunk.delta.text
            payload = {"content": chunk.delta.text}
        elif chunk.delta.type == "input_json_delta":
            # Without its start event the block may be a server tool's input, which is not a client tool call.
            if open_block is not None and open_block.type == "tool_use":
                payload = {
                    "tool_calls": [
                        {
                            "index": chunk.index,
                            "function": {"arguments": chunk.delta.partial_json},
                        }
                    ]
                }
        elif chunk.delta.type == "thinking_delta":
            if open_block is not None and open_block.thinking_block is not None:
                open_block.thinking_block["thinking"] += chunk.delta.thinking
            payload = {"reasoning": {"content": chunk.delta.thinking}}
        elif chunk.delta.type == "signature_delta":
            # The encrypted signature of the thinking block. Must be preserved unmodified
            # and passed back to Anthropic on subsequent turns (e.g. alongside tool results)
            # to maintain reasoning continuity. See https://docs.claude.com/en/docs/build-with-claude/extended-thinking
            if open_block is not None and open_block.thinking_block is not None:
                open_block.thinking_block["signature"] = chunk.delta.signature
                open_block.order_entry = {"type": "thinking"} if chunk.delta.signature else None
            payload = {"extra_content": {"anthropic": {"signature": chunk.delta.signature}}}

    elif isinstance(chunk, ContentBlockStopEvent):
        closed_block = open_blocks.get(chunk.index)
        # A block that is sent back stays here when it closes, because the end of the turn reads the order from it.
        if closed_block is not None and closed_block.order_entry is None:
            del open_blocks[chunk.index]
        if closed_block is not None and closed_block.provider_block is not None:
            payload = {"extra_content": {"anthropic": {"content_blocks": [_close_provider_block(closed_block)]}}}
        elif closed_block is not None and closed_block.thinking_block is not None:
            # A thinking block without a signature cannot be replayed, as in the non-streaming conversion.
            if closed_block.type == "redacted_thinking" or closed_block.thinking_block["signature"]:
                payload = {"extra_content": {"anthropic": {"thinking_blocks": [closed_block.thinking_block]}}}

    return payload


def _convert_usage(usage: Usage) -> CompletionUsage:
    """Convert Anthropic usage to OpenAI usage.

    Anthropic reports cache reads and writes beside ``input_tokens``. OpenAI counts them inside
    ``prompt_tokens`` and breaks them out in ``prompt_tokens_details``, so both are folded into the total.
    See: https://github.com/mozilla-ai/any-llm/issues/622
    """
    cache_read = usage.cache_read_input_tokens
    cache_write = usage.cache_creation_input_tokens
    ttl = usage.cache_creation
    prompt_tokens = usage.input_tokens + (cache_read or 0) + (cache_write or 0)
    details = None
    if cache_read is not None or cache_write is not None or ttl is not None:
        details = PromptTokensDetails(
            cached_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_creation_token_details=(
                CacheCreationTokenDetails(
                    ephemeral_5m_input_tokens=ttl.ephemeral_5m_input_tokens,
                    ephemeral_1h_input_tokens=ttl.ephemeral_1h_input_tokens,
                )
                if ttl is not None
                else None
            ),
        )
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=prompt_tokens + usage.output_tokens,
        prompt_tokens_details=details,
        inference_geo=usage.inference_geo,
        server_tool_use=(
            ServerToolUsage(web_search_requests=usage.server_tool_use.web_search_requests)
            if usage.server_tool_use is not None
            else None
        ),
    )


def _raise_for_failed_stop_reason(stop_reason: str | None) -> None:
    if stop_reason is not None and (message := ANTHROPIC_STOP_REASON_ERRORS.get(stop_reason)):
        raise ProviderError(message, code=stop_reason)


def _convert_response(response: Message) -> ChatCompletion:
    """Convert Anthropic Message to OpenAI ChatCompletion format.

    Raises:
        ProviderError: If the stop reason says the reply must be discarded.

    """
    _raise_for_failed_stop_reason(response.stop_reason)
    finish_reason_raw = response.stop_reason or "end_turn"
    finish_reason = ANTHROPIC_STOP_REASON_TO_FINISH_REASON.get(finish_reason_raw, "stop")

    content_parts: list[str] = []
    tool_calls: list[ChatCompletionMessageFunctionToolCall | ChatCompletionMessageToolCall] = []
    reasoning_content: str | None = None
    thinking_signature: str | None = None
    thinking_blocks: list[dict[str, Any]] = []
    provider_content_blocks: list[dict[str, Any]] = []
    order: list[dict[str, Any]] = []
    for content_block in response.content:
        if content_block.type == "text":
            content_parts.append(content_block.text)
            if content_block.text:
                order.append({"type": "text", "length": len(content_block.text)})
        elif content_block.type == "tool_use":
            order.append({"type": "tool_use", "id": content_block.id})
            tool_calls.append(
                ChatCompletionMessageFunctionToolCall(
                    id=content_block.id,
                    type="function",
                    function=Function(
                        name=content_block.name,
                        arguments=json.dumps(content_block.input),
                    ),
                )
            )
        elif content_block.type == "thinking":
            if reasoning_content is None:
                reasoning_content = content_block.thinking
            else:
                reasoning_content += content_block.thinking
            # The encrypted signature must be preserved and replayed unmodified on
            # subsequent turns (e.g. alongside tool results) to maintain reasoning
            # continuity. See https://docs.claude.com/en/docs/build-with-claude/extended-thinking
            if content_block.signature:
                thinking_signature = content_block.signature
                thinking_blocks.append(content_block.model_dump(mode="json", exclude_none=True))
                order.append({"type": "thinking"})
        elif content_block.type == "redacted_thinking":
            # Anthropic encrypts thinking that its safety systems flag, so the block carries
            # no readable text to surface. It is still replayed with the turn.
            thinking_blocks.append(content_block.model_dump(mode="json", exclude_none=True))
            order.append({"type": "thinking"})
        else:
            # Server-side tool invocations and results have no Chat Completions equivalent.
            # Keep their raw forms so callers do not mistake provider-executed tools for their own.
            provider_content_blocks.append(content_block.model_dump(mode="json", exclude_none=True))

    anthropic_extra_content: dict[str, Any] = {}
    if provider_content_blocks:
        anthropic_extra_content["content_blocks"] = provider_content_blocks
    if thinking_signature:
        anthropic_extra_content["signature"] = thinking_signature
    if thinking_blocks:
        anthropic_extra_content["thinking_blocks"] = thinking_blocks
    if block_order := _block_order_if_needed(order):
        anthropic_extra_content["block_order"] = block_order
        anthropic_extra_content["text_sha256"] = _text_digest("".join(content_parts))
    if stop_details := _refusal_stop_details(response):
        anthropic_extra_content["stop_details"] = stop_details

    message = ChatCompletionMessage(
        role="assistant",
        content="".join(content_parts),
        refusal=_ANTHROPIC_CONTENT_FILTER_REFUSAL if finish_reason == "content_filter" else None,
        reasoning=Reasoning(content=reasoning_content) if reasoning_content else None,
        tool_calls=tool_calls or None,
        extra_content={"anthropic": anthropic_extra_content} if anthropic_extra_content else None,
    )

    usage = _convert_usage(response.usage)

    choice = Choice(
        index=0,
        finish_reason=finish_reason,
        message=message,
    )

    # The Anthropic Messages API carries no timestamp, so ``created_at`` is absent on a
    # spec-compliant response. ``Message`` does not declare the field either, so an
    # Anthropic-compatible endpoint that sends it anyway has it kept as an unvalidated extra
    # attribute holding the raw JSON value: None for an explicit null, but also int or str.
    # A ``hasattr`` guard passes for all of those and ``.timestamp()`` then raises
    # ``AttributeError: 'NoneType' object has no attribute 'timestamp'``, failing the whole
    # completion, so only fall back to the timestamp when it really is a datetime.
    created_at = getattr(response, "created_at", None)
    created_ts = int(created_at.timestamp()) if isinstance(created_at, datetime) else 0

    return ChatCompletion(
        id=response.id,
        model=response.model,
        created=created_ts,
        object="chat.completion",
        choices=[choice],
        usage=usage,
        service_tier=response.usage.service_tier,
    )


def _convert_tool_spec(openai_tools: list[dict[str, Any]], *, provider_name: str = "anthropic") -> list[dict[str, Any]]:
    """Convert OpenAI function tools and pass other declarations through for Anthropic to validate."""
    anthropic_tools = []
    for tool in openai_tools:
        if tool.get("type") == "custom" and "custom" in tool:
            msg = "OpenAI custom tools"
            raise UnsupportedParameterError(
                msg,
                provider_name,
                "Use an OpenAI function tool or an Anthropic native tool declaration instead.",
            )
        if tool.get("type") != "function":
            anthropic_tools.append(tool.copy())
            continue

        function = tool["function"]
        # input_schema is the full JSON Schema, including references and constraints.
        # https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
        schema = {"type": "object", "properties": {}, "required": [], **(function.get("parameters") or {})}
        anthropic_tool = {
            "name": function["name"],
            "description": function.get("description", ""),
            "input_schema": schema,
        }
        anthropic_tools.append(anthropic_tool)

    return anthropic_tools


def _convert_tool_choice(params: CompletionParams) -> dict[str, Any]:
    parallel_tool_calls = params.parallel_tool_calls
    if parallel_tool_calls is None:
        parallel_tool_calls = True
    tool_choice = params.tool_choice or "auto"
    if tool_choice == "none":
        # Anthropic's "none" choice takes no other field and rejects disable_parallel_tool_use.
        return {"type": "none"}
    if tool_choice == "required":
        tool_choice = "any"
    elif isinstance(tool_choice, dict):
        if tool_choice_type := tool_choice.get("type"):
            if tool_choice_type in ("custom", "function"):
                return {
                    "type": "tool",
                    "name": tool_choice[tool_choice_type]["name"],
                    "disable_parallel_tool_use": not parallel_tool_calls,
                }
        msg = f"Unsupported tool_choice format: {tool_choice}"
        raise ValueError(msg)
    return {"type": tool_choice, "disable_parallel_tool_use": not parallel_tool_calls}


def _normalize_anthropic_schema_keyword(keyword: str, value: Any) -> Any:
    if keyword in _JSON_SCHEMA_MAPPING_KEYWORDS and isinstance(value, dict):
        return {name: _normalize_anthropic_type_arrays(schema) for name, schema in value.items()}
    if keyword in _JSON_SCHEMA_SEQUENCE_KEYWORDS and isinstance(value, list):
        return [_normalize_anthropic_type_arrays(schema) for schema in value]
    if keyword == "items" and isinstance(value, list):
        return [_normalize_anthropic_type_arrays(schema) for schema in value]
    if keyword == "items" or keyword in _JSON_SCHEMA_VALUE_KEYWORDS:
        return _normalize_anthropic_type_arrays(value)
    return value


def _contains_json_schema_ref(value: Any) -> bool:
    """Return whether a schema fragment contains a ``$ref`` keyword."""
    if not isinstance(value, dict):
        return False
    if "$ref" in value:
        return True

    for keyword, item in value.items():
        if keyword in _JSON_SCHEMA_MAPPING_KEYWORDS and isinstance(item, dict):
            if any(_contains_json_schema_ref(schema) for schema in item.values()):
                return True
        elif keyword in _JSON_SCHEMA_SEQUENCE_KEYWORDS and isinstance(item, list):
            if any(_contains_json_schema_ref(schema) for schema in item):
                return True
        elif keyword == "items" and isinstance(item, list):
            if any(_contains_json_schema_ref(schema) for schema in item):
                return True
        elif keyword == "items" or keyword in _JSON_SCHEMA_VALUE_KEYWORDS:
            if _contains_json_schema_ref(item):
                return True
    return False


def _normalize_anthropic_type_arrays(value: Any) -> Any:
    """Rewrite JSON Schema type arrays that ``anthropic.transform_schema`` rejects."""
    if not isinstance(value, dict):
        return value
    if "definitions" in value:
        msg = (
            "The Anthropic SDK schema transformer does not support legacy 'definitions'; "
            "use '$defs' and update '#/definitions/...' references to '#/$defs/...'"
        )
        raise ValueError(msg)

    normalized = {key: _normalize_anthropic_schema_keyword(key, item) for key, item in value.items()}
    type_value = value.get("type")
    if not isinstance(type_value, list):
        return normalized
    if not type_value or not all(isinstance(item, str) for item in type_value):
        msg = "JSON Schema type arrays must contain at least one string type"
        raise ValueError(msg)

    composition_constraints = [
        {keyword: normalized[keyword]} for keyword in _JSON_SCHEMA_COMPOSITION_KEYWORDS if keyword in normalized
    ]
    if any(_contains_json_schema_ref(constraint) for constraint in composition_constraints):
        msg = (
            "Anthropic structured outputs do not support combining type arrays "
            "with composition constraints containing $ref"
        )
        raise ValueError(msg)
    type_names = cast("list[str]", type_value)
    type_specific_keywords = {
        keyword
        for type_name in type_names
        for keyword in _JSON_SCHEMA_TYPE_SPECIFIC_KEYWORDS.get(type_name, ())
        if keyword in normalized
    }
    branches = [
        {
            "type": type_name,
            **{
                keyword: normalized[keyword]
                for keyword in _JSON_SCHEMA_TYPE_SPECIFIC_KEYWORDS.get(type_name, ())
                if keyword in normalized
            },
        }
        for type_name in type_names
    ]
    type_union: dict[str, Any] = {"anyOf": branches}
    root_keywords = {
        key: item
        for key, item in normalized.items()
        if key not in {"type", *_JSON_SCHEMA_COMPOSITION_KEYWORDS, *type_specific_keywords}
    }
    if composition_constraints:
        return {**root_keywords, "allOf": [type_union, *composition_constraints]}
    return {**root_keywords, **type_union}


def _convert_response_format(response_format: dict[str, Any] | type, provider_name: str) -> dict[str, Any]:
    """Convert any-llm response_format to Anthropic's output_config."""
    if is_structured_output_type(response_format):
        schema = get_json_schema(response_format)
    elif isinstance(response_format, dict):
        if response_format.get("type") == "json_schema":
            schema = response_format["json_schema"]["schema"]
        elif response_format.get("type") == "json_object":
            msg = "response_format with type 'json_object'"
            raise UnsupportedParameterError(
                msg,
                provider_name,
                "Use a Pydantic model or json_schema format instead.",
            )
        else:
            msg = f"Unsupported response_format type: {response_format.get('type')}"
            raise ValueError(msg)
    else:
        msg = f"Unsupported response_format: {response_format}"
        raise ValueError(msg)

    return {
        "format": {
            "type": "json_schema",
            "schema": transform_schema(_normalize_anthropic_type_arrays(schema)),
        }
    }


def _uses_budget_thinking(model_id: str) -> bool:
    """Return True for a Claude model that takes `budget_tokens` thinking rather than adaptive thinking."""
    return model_id.lower().startswith(_BUDGET_THINKING_MODEL_PREFIXES)


def _convert_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
    """Convert CompletionParams to kwargs for Anthropic API."""
    provider_name: str = kwargs.pop("provider_name")
    result_kwargs: dict[str, Any] = kwargs.copy()

    if params.response_format:
        result_kwargs["output_config"] = _convert_response_format(params.response_format, provider_name)
    params.max_tokens = resolve_output_token_limit(params)
    if params.max_tokens is None:
        logger.warning(f"max_tokens is required for Anthropic, setting to {DEFAULT_MAX_TOKENS}")
        params.max_tokens = DEFAULT_MAX_TOKENS

    if params.tools:
        params.tools = _convert_tool_spec(params.tools, provider_name=provider_name)

    if params.tool_choice is not None or params.parallel_tool_calls is not None:
        params.tool_choice = _convert_tool_choice(params)

    if params.reasoning_effort is None or params.reasoning_effort == "none":
        result_kwargs["thinking"] = {"type": "disabled"}
    elif params.reasoning_effort != "auto" and _uses_budget_thinking(params.model_id):
        # The budget counts toward max_tokens, so cap it to leave room for the answer.
        budget = min(
            REASONING_EFFORT_TO_THINKING_BUDGETS[params.reasoning_effort],
            params.max_tokens - _MIN_THINKING_BUDGET,
        )
        if budget < _MIN_THINKING_BUDGET:
            msg = f"reasoning_effort with max_tokens below {2 * _MIN_THINKING_BUDGET}"
            raise UnsupportedParameterError(
                msg,
                provider_name,
                f"{params.model_id} needs a thinking budget of at least {_MIN_THINKING_BUDGET} tokens plus room "
                f"for the answer. Set max_tokens to at least {2 * _MIN_THINKING_BUDGET}.",
            )
        result_kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
        if params.model_id.lower().startswith(_BUDGET_THINKING_EFFORT_MODEL_PREFIX):
            effort = REASONING_EFFORT_TO_ANTHROPIC_EFFORT[params.reasoning_effort]
            output_config = result_kwargs.get("output_config", {}).copy()
            output_config["effort"] = effort if effort in _BUDGET_THINKING_EFFORTS else "high"
            result_kwargs["output_config"] = output_config
    elif params.reasoning_effort != "auto":
        # Explicit reasoning effort enables adaptive thinking; effort alone does
        # not enable it on models whose thinking default is off.
        # https://platform.claude.com/docs/en/build-with-claude/effort#effort-with-thinking
        result_kwargs["thinking"] = {"type": "adaptive"}
        effort = REASONING_EFFORT_TO_ANTHROPIC_EFFORT[params.reasoning_effort]
        output_config = result_kwargs.get("output_config", {}).copy()
        output_config["effort"] = effort
        result_kwargs["output_config"] = output_config

    result_kwargs.update(
        params.model_dump(
            exclude_none=True,
            exclude={
                "model_id",
                "messages",
                "max_completion_tokens",
                "reasoning_effort",
                "response_format",
                "parallel_tool_calls",
                "stream_options",
            },
        )
    )
    result_kwargs["model"] = params.model_id

    if "stop" in result_kwargs:
        stop = result_kwargs.pop("stop")
        result_kwargs["stop_sequences"] = [stop] if isinstance(stop, str) else stop

    system_message, filtered_messages = _convert_messages_for_anthropic(params.messages)
    if system_message:
        result_kwargs["system"] = system_message
    result_kwargs["messages"] = filtered_messages

    return sampling_params_in_extra_body(result_kwargs)


def _convert_models_list(models_list: list[AnthropicModelInfo]) -> list[Model]:
    """Convert Anthropic models list to OpenAI format.

    ``created_at`` is required by ``ModelInfo``, but an Anthropic-compatible
    proxy or gateway may serve ``/v1/models`` in the OpenAI shape, which carries
    an integer ``created`` and no ``created_at``. The SDK constructs the model
    without validation, so the field is present but ``None``, and calling
    ``.timestamp()`` on it raises ``AttributeError: 'NoneType' object has no
    attribute 'timestamp'`` for the whole listing. Fall back to ``0`` for that
    entry instead, matching what ``_convert_response`` already does for a
    response missing the same field.
    """
    return [
        Model(
            id=model.id,
            object="model",
            created=int(model.created_at.timestamp()) if model.created_at is not None else 0,
            owned_by="anthropic",
        )
        for model in models_list
    ]
