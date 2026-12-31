from __future__ import annotations

import dataclasses
import json
import re
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from pydantic import BaseModel, TypeAdapter

from any_llm.exceptions import InvalidRequestError
from any_llm.logging import logger

if TYPE_CHECKING:
    from anthropic.types import Message as AnthropicMessage
    from anthropic.types.parsed_message import ParsedMessage

    from any_llm.types.responses import ParsedResponse


def normalize_output_config(output_config: dict[str, Any]) -> dict[str, Any]:
    """Return an Anthropic ``output_config`` in its documented shape.

    Anthropic nests the JSON schema under ``output_config.format``, so a caller holding the
    inner ``format`` object (``{"type": "json_schema", "schema": {...}}``) is one level away
    from the documented shape. Both are accepted here, and both consumers of an
    ``output_format`` dict normalize through this function so the field means the same thing
    on the native Anthropic path and on the completion bridge.

    Every field of ``output_config`` is optional, so a config that names no format is returned
    untouched: ``{"effort": "high"}`` is a valid request that sets effort alone. Requiring a
    schema belongs to the caller that needs one, which is the bridge, since translating to an
    OpenAI ``response_format`` is what cannot proceed without it.

    Raises:
        InvalidRequestError: when ``format`` is present but is not the object it has to be.
            Treating it as absent would silently re-nest the config around the malformed value.

    """
    raw_format = output_config.get("format")
    if isinstance(raw_format, dict):
        return output_config
    if raw_format is not None:
        msg = f"output_format dict has a non-object format value: {raw_format!r}"
        raise InvalidRequestError(msg)
    if "schema" in output_config or output_config.get("type") == "json_schema":
        return {"format": output_config}
    return output_config


def is_structured_output_type(response_format: Any) -> TypeGuard[type]:
    """Check if a type can be used for structured output parsing.

    Returns True for Pydantic BaseModel subclasses and dataclass types.
    """
    if not isinstance(response_format, type):
        return False
    if issubclass(response_format, BaseModel):
        return True
    if dataclasses.is_dataclass(response_format):
        return True
    return False


def get_schema_name(name: str) -> str:
    """Return a class name or schema title as a valid OpenAI ``json_schema`` name.

    OpenAI accepts only letters, digits, underscores and dashes, and at most 64 characters. A
    generic model's class name (``Page[int]``) or a schema title (``Weather report``) can hold
    more than that, and the whole request is rejected over it. Valid names are returned as is.
    """
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        return name
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name)[:64].rstrip("_") or "structured_output"


def get_json_schema(response_format: type) -> dict[str, Any]:
    """Get JSON schema from a structured output type.

    Works with both Pydantic BaseModel subclasses and dataclass types.
    """
    if issubclass(response_format, BaseModel):
        return response_format.model_json_schema()
    return TypeAdapter(response_format).json_schema()


def parse_json_content(response_format: type, content: str) -> Any:
    """Parse JSON content into the given structured type.

    Works with both Pydantic BaseModel subclasses and dataclass types.
    """
    if issubclass(response_format, BaseModel):
        return response_format.model_validate_json(content)
    return TypeAdapter(response_format).validate_json(content)


def _make_schema_strict(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce ``additionalProperties: false`` and require every property.

    Fallback used only if OpenAI's private strict-schema helper is unavailable; covers the
    common object/array/$defs cases (it does not rewrite optional fields as nullable).
    """

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("type") == "object" and "properties" in obj:
                obj["additionalProperties"] = False
                obj["required"] = list(obj["properties"].keys())
            for value in obj.values():
                _walk(value)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(schema)
    return schema


def get_strict_json_schema(response_format: type) -> dict[str, Any]:
    """Get a strict JSON schema (``additionalProperties: false``, all fields required).

    Mirrors the schema the OpenAI SDK emits for ``responses.parse()``/``chat.completions.parse()``
    so the manual dataclass path stays byte-for-byte compatible with the native BaseModel path.
    Works with both Pydantic BaseModel subclasses and dataclass types.
    """
    schema = get_json_schema(response_format)
    try:
        from openai.lib._pydantic import _ensure_strict_json_schema
    except ImportError:  # pragma: no cover - private SDK helper relocated/removed
        return _make_schema_strict(schema)
    return _ensure_strict_json_schema(schema, path=(), root=schema)


def build_responses_text_format(response_format: type) -> dict[str, Any]:
    """Build the Responses API ``text`` config that requests schema-conformant JSON.

    Used by providers that cannot call ``client.responses.parse()`` (e.g. the
    OpenResponses providers) so the model still emits JSON matching the schema.
    The schema is made strict to match what ``responses.parse()`` sends for
    BaseModel types: OpenAI requires ``additionalProperties: false``, and lenient
    providers (Groq, HuggingFace) only echo back a complete ``text.format`` (with
    the ``schema`` field) when ``strict`` is set. Works with both Pydantic
    BaseModel subclasses and dataclass types.
    """
    return {
        "format": {
            "type": "json_schema",
            "strict": True,
            "name": get_schema_name(response_format.__name__),
            "schema": get_strict_json_schema(response_format),
        }
    }


def parse_responses_output(response: Any, response_format: type) -> ParsedResponse[Any] | None:
    """Normalize a raw Responses result into a ``ParsedResponse`` with ``output_parsed``.

    Builds the ``ParsedResponse`` with the OpenAI SDK's tolerant ``construct_type_unchecked``
    (the same primitive ``responses.parse()`` uses for Pydantic models) rather than strictly
    re-validating the whole response. Strict validation is brittle: providers can return output
    items that a raw ``Response`` accepts but the stricter ``ParsedResponse`` output union
    rejects (e.g. Fireworks echoes the request input back as a ``role="user"`` / ``input_text``
    message). Parse ``output_text`` into ``response_format`` for final-answer messages and
    messages without a phase. Preserve commentary and other output items. Works with
    both Pydantic ``BaseModel`` subclasses and dataclass types.

    Returns ``None`` (after logging a warning) if ``response`` is not an OpenAI ``Response``
    (e.g. an OpenResponses ``ResponseResource`` whose schema diverges), so callers can fall
    back to the original object.
    """
    # construct_type_unchecked is a private OpenAI SDK helper (the same one responses.parse()
    # uses) with no public equivalent: it does lenient type coercion, which is exactly what we
    # need here. Pydantic's model_validate cannot replace it because strict validation is what
    # breaks on non-standardized provider output. If the SDK relocates it, this import breaks
    # loudly in CI; the repo already depends on other openai.lib internals (see the HF provider).
    from openai._models import construct_type_unchecked

    from any_llm.types.responses import ParsedResponse, Response

    if not isinstance(response, Response):
        logger.warning(
            "Could not normalize %s into a ParsedResponse; returning it without output_parsed.",
            type(response).__name__,
        )
        return None

    # by_alias=True preserves alias-only fields (e.g. ResponseFormatTextJSONSchemaConfig.schema,
    # whose Python attribute is schema_); warnings=False silences serialization notices for
    # provider output items that diverge from the strict response schema.
    dumped = response.model_dump(by_alias=True, warnings=False)

    # Non-text content (refusals, echoed ``input_text``) and non-message items are left as-is.
    for item in dumped.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        if item.get("phase") not in (None, "final_answer"):
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and content.get("type") == "output_text" and content.get("text"):
                content["parsed"] = parse_json_content(response_format, content["text"])

    return construct_type_unchecked(type_=ParsedResponse[Any], value=dumped)


def build_parsed_message(message: AnthropicMessage, output_format: type | dict[str, Any]) -> ParsedMessage[Any]:
    """Build Anthropic's ``ParsedMessage`` from a Messages API response.

    Mirrors what ``client.messages.parse`` returns: each text block becomes a
    ``ParsedTextBlock`` whose ``parsed_output`` holds the parsed value, and the message's
    ``parsed_output`` property surfaces the first one. Used for providers without a native
    parse helper so the structured-output result shape matches Anthropic's exactly.

    ``output_format`` is either a structured-output type (Pydantic ``BaseModel`` subclass or
    dataclass), in which case ``parsed_output`` holds the typed object, or a raw Anthropic
    ``output_config`` dict, in which case ``parsed_output`` holds the parsed JSON (a plain
    ``dict``/``list``) and the generics are parametrized as ``Any``.
    """
    from anthropic.types import TextBlock
    from anthropic.types.beta import BetaTextBlock
    from anthropic.types.parsed_message import ParsedMessage, ParsedTextBlock

    def _parse(text: str) -> object:
        if is_structured_output_type(output_format):
            return parse_json_content(output_format, text)
        return json.loads(text)

    # Parametrize the generics at runtime so pydantic validates parsed_output against the
    # requested type; route through Any since a type held in a variable is not valid as a
    # static type parameter, and a raw schema has no Python type to validate against.
    parsed_text_block: Any = ParsedTextBlock
    parsed_message: Any = ParsedMessage
    type_param: Any = output_format if is_structured_output_type(output_format) else Any
    text_block_cls = parsed_text_block[type_param]
    message_cls = parsed_message[type_param]

    # A refused turn's text is the refusal or a partial answer, and a schema_enforcement_failed one
    # does not match the schema. Neither is the requested JSON, so both are left unparsed.
    unusable = message.stop_reason in ("refusal", "schema_enforcement_failed")
    content: list[Any] = []
    for block in message.content:
        if isinstance(block, BetaTextBlock):
            block = TextBlock.model_validate(block.model_dump())
        if isinstance(block, TextBlock):
            parsed = _parse(block.text) if block.text and not unusable else None
            content.append(
                text_block_cls(type="text", text=block.text, citations=block.citations, parsed_output=parsed)
            )
        else:
            content.append(block)

    # stop_reason is assigned after construction: the SDK's Literal rejects reasons newer than the
    # installed release, which the response must still carry through.
    data = message.model_dump(exclude={"content", "stop_reason"})
    result: ParsedMessage[Any] = message_cls(**data, content=content)
    result.stop_reason = cast("Any", message.stop_reason)
    return result
