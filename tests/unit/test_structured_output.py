import dataclasses
import json
from typing import Any, Generic, TypeVar

import pytest
from openai.types.responses import ResponseOutputMessage, ResponseOutputText
from pydantic import BaseModel

from any_llm.types.responses import ParsedResponse, Response
from any_llm.utils.structured_output import (
    build_parsed_message,
    build_responses_text_format,
    get_json_schema,
    get_schema_name,
    is_structured_output_type,
    parse_json_content,
    parse_responses_output,
)


def _make_response(text: str) -> Response:
    message = ResponseOutputMessage(
        id="msg-1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )
    return Response(
        id="resp-1",
        created_at=0,
        model="test-model",
        object="response",
        output=[message],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


class PydanticModel(BaseModel):
    name: str
    age: int


T = TypeVar("T")


class GenericModel(BaseModel, Generic[T]):
    value: T


@dataclasses.dataclass
class DataclassModel:
    name: str
    age: int


def test_is_structured_output_type_basemodel() -> None:
    assert is_structured_output_type(PydanticModel) is True


def test_is_structured_output_type_dataclass() -> None:
    assert is_structured_output_type(DataclassModel) is True


def test_is_structured_output_type_dict() -> None:
    assert is_structured_output_type({"type": "json_object"}) is False


def test_is_structured_output_type_none() -> None:
    assert is_structured_output_type(None) is False


def test_is_structured_output_type_str() -> None:
    assert is_structured_output_type(str) is False


def test_is_structured_output_type_instance() -> None:
    assert is_structured_output_type(DataclassModel(name="test", age=1)) is False


def test_get_json_schema_basemodel() -> None:
    schema = get_json_schema(PydanticModel)
    assert schema["type"] == "object"
    assert "name" in schema["properties"]
    assert "age" in schema["properties"]


def test_get_json_schema_dataclass() -> None:
    schema = get_json_schema(DataclassModel)
    assert schema["type"] == "object"
    assert "name" in schema["properties"]
    assert "age" in schema["properties"]


def test_parse_json_content_basemodel() -> None:
    result = parse_json_content(PydanticModel, '{"name": "Alice", "age": 30}')
    assert isinstance(result, PydanticModel)
    assert result.name == "Alice"
    assert result.age == 30


def test_parse_json_content_dataclass() -> None:
    result = parse_json_content(DataclassModel, '{"name": "Alice", "age": 30}')
    assert isinstance(result, DataclassModel)
    assert result.name == "Alice"
    assert result.age == 30


def test_parse_json_content_dataclass_nested() -> None:
    @dataclasses.dataclass
    class Address:
        city: str
        country: str

    @dataclasses.dataclass
    class Person:
        name: str
        address: Address

    result: Any = parse_json_content(Person, '{"name": "Alice", "address": {"city": "Paris", "country": "France"}}')
    assert isinstance(result, Person)
    assert result.name == "Alice"
    assert isinstance(result.address, Address)
    assert result.address.city == "Paris"


def test_build_responses_text_format_basemodel() -> None:
    text_config = build_responses_text_format(PydanticModel)
    fmt = text_config["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["name"] == "PydanticModel"
    assert "name" in fmt["schema"]["properties"]


def test_build_responses_text_format_dataclass() -> None:
    text_config = build_responses_text_format(DataclassModel)
    assert text_config["format"]["name"] == "DataclassModel"
    assert "age" in text_config["format"]["schema"]["properties"]


def test_build_responses_text_format_generic_model_has_valid_name() -> None:
    assert build_responses_text_format(GenericModel[int])["format"]["name"] == "GenericModel_int"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("PydanticModel", "PydanticModel"),
        ("_my-schema_2", "_my-schema_2"),
        ("Page[int]", "Page_int"),
        ("Pair[str, list[int]]", "Pair_str_list_int"),
        ("Weather report", "Weather_report"),
        ("天气", "structured_output"),
        ("", "structured_output"),
        ("a" * 65, "a" * 64),
    ],
)
def test_get_schema_name(name: str, expected: str) -> None:
    assert get_schema_name(name) == expected


def test_build_responses_text_format_is_strict() -> None:
    """The text format must be strict so OpenAI accepts it and lenient providers echo the schema back."""
    for model in (PydanticModel, DataclassModel):
        fmt = build_responses_text_format(model)["format"]
        assert fmt["strict"] is True
        assert fmt["schema"]["additionalProperties"] is False


def test_make_schema_strict_fallback() -> None:
    """The fallback (used if OpenAI's private helper disappears) enforces strictness on nested objects."""
    from any_llm.utils.structured_output import _make_schema_strict

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "nested": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
    }
    strict = _make_schema_strict(schema)
    assert strict["additionalProperties"] is False
    assert strict["required"] == ["name", "nested"]
    assert strict["properties"]["nested"]["additionalProperties"] is False
    assert strict["properties"]["nested"]["required"] == ["x"]


def test_parse_responses_output_roundtrips_json_schema_text_format() -> None:
    """Regression: a json_schema text.format must survive the model_dump round-trip.

    The OpenAI type stores the schema under the Python attribute ``schema_`` with an alias of
    ``schema``; dumping without ``by_alias=True`` drops it and re-validation fails.
    """
    from openai.types.responses import ResponseFormatTextJSONSchemaConfig
    from openai.types.responses.response_text_config import ResponseTextConfig

    response = _make_response('{"name": "Carol", "age": 5}')
    response.text = ResponseTextConfig(
        format=ResponseFormatTextJSONSchemaConfig.model_validate(
            {
                "name": "DataclassModel",
                "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
                "type": "json_schema",
                "strict": True,
            }
        )
    )

    parsed = parse_responses_output(response, DataclassModel)
    assert isinstance(parsed, ParsedResponse)
    assert isinstance(parsed.output_parsed, DataclassModel)
    assert parsed.output_parsed.age == 5


def test_parse_responses_output_basemodel() -> None:
    parsed = parse_responses_output(_make_response('{"name": "Alice", "age": 30}'), PydanticModel)
    assert isinstance(parsed, ParsedResponse)
    assert isinstance(parsed.output_parsed, PydanticModel)
    assert parsed.output_parsed.name == "Alice"


def test_parse_responses_output_dataclass() -> None:
    parsed = parse_responses_output(_make_response('{"name": "Bob", "age": 7}'), DataclassModel)
    assert isinstance(parsed, ParsedResponse)
    assert isinstance(parsed.output_parsed, DataclassModel)
    assert parsed.output_parsed.age == 7


def test_parse_responses_output_returns_none_when_not_normalizable() -> None:
    class NotAResponse(BaseModel):
        output: list[Any] = []

    result = parse_responses_output(NotAResponse(), PydanticModel)
    assert result is None


def test_parse_responses_output_skips_non_message_output() -> None:
    """Non-message outputs and non-text content (e.g. tool calls, refusals) are skipped; the message is parsed."""
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputRefusal

    function_call = ResponseFunctionToolCall(
        id="fc-1", type="function_call", call_id="call-1", name="do_thing", arguments="{}", status="completed"
    )
    message = ResponseOutputMessage(
        id="msg-1",
        type="message",
        role="assistant",
        status="completed",
        content=[
            ResponseOutputRefusal(type="refusal", refusal="n/a"),
            ResponseOutputText(type="output_text", text='{"name": "Alice", "age": 30}', annotations=[]),
        ],
    )
    response = Response(
        id="resp-1",
        created_at=0,
        model="test-model",
        object="response",
        output=[function_call, message],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )

    parsed = parse_responses_output(response, PydanticModel)
    assert isinstance(parsed, ParsedResponse)
    assert isinstance(parsed.output_parsed, PydanticModel)
    assert parsed.output_parsed.name == "Alice"


def test_parse_responses_output_tolerates_echoed_input_items() -> None:
    """Providers like Fireworks echo the request input back as a user/input_text output item.

    A raw Response accepts it but strict ParsedResponse validation does not, so parsing must
    skip it and still extract output_parsed from the real assistant output_text.
    """
    from openai._models import construct_type_unchecked

    echoed_input = {
        "id": "msg-0",
        "type": "message",
        "role": "user",
        "status": "completed",
        "content": [{"type": "input_text", "text": "What is the capital of France?"}],
    }
    assistant = ResponseOutputMessage(
        id="msg-1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text='{"name": "Bob", "age": 7}', annotations=[])],
    )
    # Build a Response that carries the non-conformant echoed-input item without validating it.
    response = construct_type_unchecked(
        type_=Response,
        value={
            "id": "resp-1",
            "created_at": 0,
            "model": "test-model",
            "object": "response",
            "output": [echoed_input, assistant.model_dump()],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        },
    )

    parsed = parse_responses_output(response, DataclassModel)
    assert isinstance(parsed, ParsedResponse)
    assert isinstance(parsed.output_parsed, DataclassModel)
    assert parsed.output_parsed.age == 7
    # The echoed input item is preserved, not dropped.
    assert len(parsed.output) == 2


def _make_anthropic_message(content: list[Any]) -> Any:
    from any_llm.types.messages import MessageResponse, MessageUsage

    return MessageResponse(
        id="msg-1",
        type="message",
        role="assistant",
        model="test-model",
        stop_reason="end_turn",
        content=content,
        usage=MessageUsage(input_tokens=1, output_tokens=1),
    )


def test_build_parsed_message_parses_text_blocks() -> None:
    from anthropic.types import TextBlock
    from anthropic.types.parsed_message import ParsedMessage, ParsedTextBlock

    message = _make_anthropic_message([TextBlock(type="text", text='{"name": "Alice", "age": 30}')])
    parsed = build_parsed_message(message, PydanticModel)

    assert isinstance(parsed, ParsedMessage)
    assert isinstance(parsed.parsed_output, PydanticModel)
    assert parsed.parsed_output.name == "Alice"
    block = parsed.content[0]
    assert isinstance(block, ParsedTextBlock)
    assert block.parsed_output == parsed.parsed_output
    assert block.text == '{"name": "Alice", "age": 30}'


def test_build_parsed_message_dataclass() -> None:
    from anthropic.types import TextBlock

    message = _make_anthropic_message([TextBlock(type="text", text='{"name": "Bob", "age": 7}')])
    parsed = build_parsed_message(message, DataclassModel)

    assert parsed.parsed_output == DataclassModel(name="Bob", age=7)


def test_build_parsed_message_passes_non_text_blocks_through() -> None:
    """Tool-use blocks survive unchanged; empty text blocks get parsed_output=None."""
    from anthropic.types import TextBlock, ToolUseBlock
    from anthropic.types.parsed_message import ParsedTextBlock

    tool_block = ToolUseBlock(type="tool_use", id="tu-1", name="do_thing", input={})
    message = _make_anthropic_message([tool_block, TextBlock(type="text", text="")])
    parsed = build_parsed_message(message, PydanticModel)

    assert parsed.content[0] == tool_block
    text_block = parsed.content[1]
    assert isinstance(text_block, ParsedTextBlock)
    assert text_block.parsed_output is None
    assert parsed.parsed_output is None


@pytest.mark.parametrize(
    "output_format",
    [PydanticModel, {"format": {"type": "json_schema", "schema": {"type": "object"}}}],
)
@pytest.mark.parametrize("stop_reason", ["refusal", "schema_enforcement_failed"])
def test_build_parsed_message_leaves_unusable_text_unparsed(
    output_format: type | dict[str, Any], stop_reason: str
) -> None:
    """The turn keeps its text but is not parsed, so the caller can read stop_reason instead of catching."""
    from anthropic.types import TextBlock
    from anthropic.types.parsed_message import ParsedTextBlock

    message = _make_anthropic_message([TextBlock(type="text", text="I cannot help with that.")]).model_copy(
        update={"stop_reason": stop_reason}
    )
    parsed = build_parsed_message(message, output_format)

    assert parsed.stop_reason == stop_reason
    block = parsed.content[0]
    assert isinstance(block, ParsedTextBlock)
    assert block.text == "I cannot help with that."
    assert block.parsed_output is None
    assert parsed.parsed_output is None


def test_build_parsed_message_raw_output_config_dict() -> None:
    """A raw output_config dict yields a ParsedMessage whose parsed_output is plain JSON."""
    from anthropic.types import TextBlock
    from anthropic.types.parsed_message import ParsedMessage, ParsedTextBlock

    output_config = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    message = _make_anthropic_message([TextBlock(type="text", text='{"name": "Alice", "age": 30}')])
    parsed = build_parsed_message(message, output_config)

    assert isinstance(parsed, ParsedMessage)
    # No Python type to validate into: parsed_output is the JSON-loaded object.
    assert parsed.parsed_output == {"name": "Alice", "age": 30}
    block = parsed.content[0]
    assert isinstance(block, ParsedTextBlock)
    assert block.parsed_output == {"name": "Alice", "age": 30}


def test_build_parsed_message_raw_dict_malformed_json_raises() -> None:
    """Malformed text on the raw-dict path raises raw, mirroring the typed path.

    The typed path lets pydantic's ValidationError propagate; the raw-dict path
    likewise lets json.loads raise JSONDecodeError (a ValueError subclass) rather
    than wrapping it, so both stay consistent.
    """
    from anthropic.types import TextBlock

    output_config = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    message = _make_anthropic_message([TextBlock(type="text", text="{not valid json")])

    with pytest.raises(json.JSONDecodeError):
        build_parsed_message(message, output_config)
