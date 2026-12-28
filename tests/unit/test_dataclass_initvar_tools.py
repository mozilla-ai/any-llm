from dataclasses import InitVar, dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, ClassVar

from pydantic import Field, TypeAdapter
from pydantic.dataclasses import dataclass as pydantic_dataclass

from any_llm.tools import callable_to_tool

if TYPE_CHECKING:
    from decimal import Decimal


@dataclass
class TokenWindow:
    tokens: list[int]
    offset: InitVar[int]
    limit: InitVar[int] = 2
    count: int = field(init=False)
    unit: ClassVar[str] = "tokens"

    def __post_init__(self, offset: int, limit: int) -> None:
        self.tokens = self.tokens[offset : offset + limit]
        self.count = len(self.tokens)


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
    window = TypeAdapter(TokenWindow).validate_python(payload)
    assert window.tokens == [20, 30]
    assert window.count == 2


@pydantic_dataclass
class ScaledValue:
    value: float
    factor: InitVar[float] = Field(alias="scale")
    original: float = field(init=False, default=0.0)

    def __post_init__(self, factor: float) -> None:
        self.original = self.value
        self.value *= factor


def test_tool_schema_preserves_pydantic_initvar_alias() -> None:
    def report(reading: ScaledValue) -> None:
        """Report a scaled reading."""

    schema = callable_to_tool(report)["function"]["parameters"]["properties"]["reading"]
    assert schema["properties"] == {"value": {"type": "number"}, "scale": {"type": "number"}}
    assert schema["required"] == ["value", "scale"]
    reading = TypeAdapter(ScaledValue).validate_python({"value": 2, "scale": 3})
    assert reading.value == 6
    assert reading.original == 2


def test_tool_schema_includes_bare_initvar() -> None:
    @dataclass
    class Prompt:
        context: InitVar  # type: ignore[type-arg]

    def run(prompt: Prompt) -> None:
        """Run a prompt."""

    schema = callable_to_tool(run)["function"]["parameters"]["properties"]["prompt"]
    assert schema["properties"] == {"context": {"type": "string"}}
    assert schema["required"] == ["context"]


@dataclass
class Window:
    class Position(IntEnum):
        START = 0
        END = -1

    offset: InitVar["Position"]


@dataclass
class WeightedWindow(Window):
    limit: InitVar["int"]
    weight: InitVar["Decimal"]


def test_tool_schema_resolves_quoted_initvars_in_the_declaring_class() -> None:
    def decode(window: WeightedWindow) -> None:
        """Decode a slice of tokens."""

    schema = callable_to_tool(decode)["function"]["parameters"]["properties"]["window"]
    assert schema["properties"] == {
        "offset": {"type": "integer", "enum": [0, -1]},
        "limit": {"type": "integer"},
        "weight": {"type": "string"},
    }
    assert schema["required"] == ["offset", "limit", "weight"]
