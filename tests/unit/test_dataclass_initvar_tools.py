from dataclasses import InitVar, dataclass
from typing import ClassVar

from pydantic import Field, TypeAdapter
from pydantic.dataclasses import dataclass as pydantic_dataclass

from any_llm.tools import callable_to_tool


@dataclass
class TokenWindow:
    tokens: list[int]
    offset: InitVar[int]
    limit: InitVar[int] = 2
    unit: ClassVar[str] = "tokens"

    def __post_init__(self, offset: int, limit: int) -> None:
        self.tokens = self.tokens[offset : offset + limit]


def test_tool_schema_includes_required_and_defaulted_initvars() -> None:
    def decode(window: TokenWindow) -> None:
        """Decode a slice of tokens."""

    schema = callable_to_tool(decode)["function"]["parameters"]["properties"]["window"]
    assert schema["properties"] == {
        "tokens": {"type": "array", "items": {"type": "integer"}},
        "offset": {"type": "integer"},
        "limit": {"type": "integer"},
    }
    assert schema["required"] == ["tokens", "offset"]
    payload = {"tokens": [10, 20, 30, 40], "offset": 1}
    assert TypeAdapter(TokenWindow).validate_python(payload).tokens == [20, 30]


@pydantic_dataclass
class ScaledValue:
    value: float
    factor: InitVar[float] = Field(alias="scale")

    def __post_init__(self, factor: float) -> None:
        self.value *= factor


def test_tool_schema_preserves_pydantic_initvar_alias() -> None:
    def report(reading: ScaledValue) -> None:
        """Report a scaled reading."""

    schema = callable_to_tool(report)["function"]["parameters"]["properties"]["reading"]
    assert schema["properties"] == {"value": {"type": "number"}, "scale": {"type": "number"}}
    assert schema["required"] == ["value", "scale"]
    assert TypeAdapter(ScaledValue).validate_python({"value": 2, "scale": 3}).value == 6
