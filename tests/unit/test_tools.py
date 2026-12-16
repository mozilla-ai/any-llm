import enum
import json
import typing
from collections import ChainMap, Counter, OrderedDict, defaultdict, deque
from collections.abc import (
    Collection,
    Iterable,
    Mapping,
    MutableMapping,
    MutableSequence,
    MutableSet,
    Sequence,
)
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Annotated, Any, Literal, NewType, NotRequired, TypedDict

import pytest
from pydantic import BaseModel

from any_llm.tools import callable_to_tool, prepare_tools


def test_callable_to_tool_basic() -> None:
    """Test basic callable to tool conversion."""

    def add_numbers(a: int, b: int) -> int:
        """Add two numbers together."""
        return a + b

    tool = callable_to_tool(add_numbers)

    assert tool["type"] == "function"
    assert tool["function"]["name"] == "add_numbers"
    assert tool["function"]["description"] == "Add two numbers together."

    params = tool["function"]["parameters"]
    assert params["type"] == "object"
    assert set(params["required"]) == {"a", "b"}
    assert params["properties"]["a"]["type"] == "integer"
    assert params["properties"]["b"]["type"] == "integer"


def test_callable_to_tool_with_optional_params() -> None:
    """Test callable with optional parameters."""

    def greet(name: str, greeting: str = "Hello") -> str:
        """Greet someone."""
        return f"{greeting}, {name}!"

    tool = callable_to_tool(greet)

    params = tool["function"]["parameters"]
    assert params["required"] == ["name"]  # Only required parameter
    assert "greeting" in params["properties"]
    assert params["properties"]["name"]["type"] == "string"
    assert params["properties"]["greeting"]["type"] == "string"


def test_callable_to_tool_missing_docstring() -> None:
    """Test that function without docstring raises error."""

    def no_doc_function(x: int) -> int:
        return x

    with pytest.raises(ValueError, match="must have a docstring"):
        callable_to_tool(no_doc_function)


def test_prepare_tools_mixed() -> None:
    """Test prepare_tools with mix of callables and dicts."""

    def my_function(x: int) -> int:
        """My function."""
        return x

    existing_tool = {
        "type": "function",
        "function": {
            "name": "existing_tool",
            "description": "An existing tool",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }

    tools = prepare_tools([my_function, existing_tool])

    assert len(tools) == 2
    assert tools[0]["function"]["name"] == "my_function"
    assert tools[1]["function"]["name"] == "existing_tool"


def test_callable_to_tool() -> None:
    """Ensure list/dict annotations produce items/additionalProperties."""

    class AnArg(BaseModel):
        thing: str

    class UserTD(TypedDict):
        id: int
        name: NotRequired[str]

    @dataclass
    class UserDC:
        a: int
        b: str = "x"

    class Color(enum.Enum):
        RED = "red"
        BLUE = "blue"

    def another_tool(
        country: str,
        listing: list,  # type: ignore[type-arg]
        dicting: dict,  # type: ignore[type-arg]
        pydantic_arg: AnArg,
        list_specified: list[float],
        dict_specified: dict[str, int],
        union_specified: str | int,
        maybe_text: str | None = None,
        maybe_anything: Any = None,
        text: str = "t",
        number: int = 1,
        real: float = 1.0,
        flag: bool = False,
        data: bytes = b"x",
        ts: datetime = datetime(2000, 1, 1),  # noqa: DTZ001
        d: date = date(2000, 1, 1),
        t: time = time(0, 0, 0),
        set_nums: set[int] = frozenset({1}),  # type: ignore[assignment]
        frozenset_text: frozenset[str] = frozenset({"a"}),
        seq_nums: Sequence[int] = (),
        tup_any: tuple = tuple(),  # type: ignore[type-arg]  # noqa: C408
        tup_var: tuple[int, ...] = (1, 2, 3),
        tup_fixed: tuple[int, str] = (1, "a"),
        mapping_generic: Mapping[str, bool] = {},
        typed: UserTD = {"id": 1},  # noqa: B006
        data_class: UserDC = UserDC(1),  # noqa: B008
        literal_meta: Annotated[str, "meta"] | None = None,
        literal_ab: Literal["a", "b"] = "a",
        enum_color: Color = Color.RED,
        annotated_int: Annotated[int, "meta"] = 1,
        opt_int: int | None = None,
        union_three: str | float | bool = 1,
    ) -> None:
        """This is a docstring"""
        return

    tool = callable_to_tool(another_tool)

    params = tool["function"]["parameters"]
    props = params["properties"]

    assert props["listing"]["type"] == "array"
    assert "items" in props["listing"]

    assert props["dicting"]["type"] == "object"
    assert "additionalProperties" in props["dicting"]
    assert props["dicting"]["additionalProperties"]["type"] == "string"

    assert props["list_specified"]["type"] == "array"
    assert props["list_specified"]["items"]["type"] == "number"

    assert props["dict_specified"]["type"] == "object"
    assert props["dict_specified"]["additionalProperties"]["type"] == "integer"

    assert "anyOf" in props["union_specified"]
    assert len(props["union_specified"]["anyOf"]) == 2
    assert props["union_specified"]["anyOf"][0]["type"] == "string"
    assert props["union_specified"]["anyOf"][1]["type"] == "integer"

    assert props["maybe_text"]["type"] == "string"
    assert "maybe_text" not in params["required"]

    # Any type defaults to string and is not required when default provided
    assert props["maybe_anything"]["type"] == "string"
    assert "maybe_anything" not in params["required"]

    assert props["pydantic_arg"]["type"] == "object"
    assert props["pydantic_arg"]["properties"]["thing"]["type"] == "string"

    assert props["text"]["type"] == "string"
    assert props["number"]["type"] == "integer"
    assert props["real"]["type"] == "number"
    assert props["flag"]["type"] == "boolean"

    assert props["data"]["type"] == "string"
    assert props["data"]["contentEncoding"] == "base64"

    assert props["ts"]["type"] == "string"
    assert props["ts"]["format"] == "date-time"
    assert props["d"]["type"] == "string"
    assert props["d"]["format"] == "date"
    assert props["t"]["type"] == "string"
    assert props["t"]["format"] == "time"

    assert props["set_nums"]["type"] == "array"
    assert props["set_nums"]["items"]["type"] == "integer"
    assert props["set_nums"]["uniqueItems"] is True

    assert props["frozenset_text"]["type"] == "array"
    assert props["frozenset_text"]["items"]["type"] == "string"
    assert props["frozenset_text"]["uniqueItems"] is True

    assert props["seq_nums"]["type"] == "array"
    assert props["seq_nums"]["items"]["type"] == "integer"

    assert props["tup_any"]["type"] == "string"

    assert props["tup_var"]["type"] == "array"
    assert props["tup_var"]["items"]["type"] == "integer"

    assert props["tup_fixed"]["type"] == "array"
    assert len(props["tup_fixed"]["prefixItems"]) == 2
    assert props["tup_fixed"]["prefixItems"][0]["type"] == "integer"
    assert props["tup_fixed"]["prefixItems"][1]["type"] == "string"
    assert props["tup_fixed"]["minItems"] == 2
    assert props["tup_fixed"]["maxItems"] == 2

    assert props["mapping_generic"]["type"] == "object"
    assert props["mapping_generic"]["additionalProperties"]["type"] == "boolean"

    assert props["typed"]["type"] == "object"
    assert props["typed"]["properties"]["id"]["type"] == "integer"
    assert "required" in props["typed"]
    assert "id" in props["typed"]["required"]

    assert props["data_class"]["type"] == "object"
    assert props["data_class"]["properties"]["a"]["type"] == "integer"
    assert props["data_class"]["properties"]["b"]["type"] == "string"
    assert "a" in props["data_class"].get("required", [])

    assert props["literal_meta"]["type"] == "string"

    assert props["literal_ab"]["enum"] == ["a", "b"]
    assert props["literal_ab"]["type"] == "string"

    assert props["enum_color"]["enum"] == ["red", "blue"]
    assert props["enum_color"]["type"] == "string"

    assert props["annotated_int"]["type"] == "integer"

    assert props["opt_int"]["type"] == "integer"

    assert "anyOf" in props["union_three"]
    assert len(props["union_three"]["anyOf"]) == 3
    assert {s["type"] for s in props["union_three"]["anyOf"]} == {"string", "number", "boolean"}


def test_callable_to_tool_overlapping_unions_use_any_of() -> None:
    """Overlapping union branches must not be combined with oneOf, which rejects values matching two branches."""

    def overlapping(
        number: int | float,  # noqa: PYI041
        numbers: list[int | float],
        named_numbers: dict[str, int | float],
        when: str | datetime,
    ) -> None:
        """Accept overlapping unions."""

    props = callable_to_tool(overlapping)["function"]["parameters"]["properties"]
    numeric = {"anyOf": [{"type": "integer"}, {"type": "number"}]}

    assert {k: v for k, v in props["number"].items() if k != "description"} == numeric
    assert props["numbers"]["items"] == numeric
    assert props["named_numbers"]["additionalProperties"] == numeric
    assert props["when"]["anyOf"] == [{"type": "string"}, {"type": "string", "format": "date-time"}]
    assert all("oneOf" not in prop for prop in props.values())


def test_prepare_tools_with_built_in() -> None:
    """Test prepare_tools respects built-in tools."""

    class BuiltInTool:
        pass

    def custom_tool(x: int) -> int:
        """A custom tool."""
        return x

    tools = prepare_tools([BuiltInTool(), custom_tool], built_in_tools=[BuiltInTool])
    assert len(tools) == 2
    assert isinstance(tools[0], BuiltInTool)
    assert tools[1]["function"]["name"] == "custom_tool"


def test_callable_to_tool_literal_of_enum_members_uses_values() -> None:
    """Enum members inside a Literal are listed by value, so the schema is JSON serializable."""

    class Unit(enum.Enum):
        C = "celsius"
        F = "fahrenheit"

    class Level(enum.IntEnum):
        LOW = 1
        HIGH = 2

    def get_weather(unit: Literal[Unit.C, Unit.F], level: Literal[Level.LOW] = Level.LOW) -> str:
        """Get the weather."""
        return ""

    tool = callable_to_tool(get_weather)
    props = tool["function"]["parameters"]["properties"]

    assert props["unit"]["enum"] == ["celsius", "fahrenheit"]
    assert props["unit"]["type"] == "string"
    assert props["level"]["enum"] == [1]
    assert type(props["level"]["enum"][0]) is int
    assert props["level"]["type"] == "integer"
    json.dumps(tool)


def test_callable_to_tool_newtype_parameters() -> None:
    UserId = NewType("UserId", int)
    AdminId = NewType("AdminId", UserId)

    def assign_users(
        admin: AdminId,
        users: list[UserId],
        owner: Annotated[UserId, "owner"],
        quotas: dict[str, UserId],
    ) -> None:
        """Assign users to an admin."""

    properties = callable_to_tool(assign_users)["function"]["parameters"]["properties"]
    assert properties["admin"]["type"] == "integer"
    assert properties["users"]["items"] == {"type": "integer"}
    assert properties["owner"]["type"] == "integer"
    assert properties["quotas"]["additionalProperties"] == {"type": "integer"}


def test_callable_to_tool_collection_hints() -> None:
    """Abstract and concrete collection annotations produce array or object schemas."""

    class Payload(BaseModel):
        tags: Iterable[str]
        weights: MutableMapping[str, float]
        counts: Counter[str]

    def process(
        tags: Iterable[str],
        ids: Collection[int],
        scores: MutableSequence[float],
        unique_names: AbstractSet[str],
        mutable_ids: MutableSet[int],
        queue: deque[int],
        weights: MutableMapping[str, float],
        grouped: defaultdict[str, list[int]],
        ordered: OrderedDict[str, bool],
        merged: ChainMap[str, int],
        counts: Counter[str],
        typing_aliases: typing.Deque[str],  # noqa: UP006
        typing_set: typing.AbstractSet[int],
        typing_mapping: typing.DefaultDict[str, float],  # noqa: UP006
        typing_counter: typing.Counter[str],
        payload: Payload,
        optional_tags: Iterable[int] | None = None,
        annotated_map: Annotated[MutableMapping[str, bool], "meta"] | None = None,
    ) -> None:
        """Process collection parameters."""

    props = callable_to_tool(process)["function"]["parameters"]["properties"]

    assert props["tags"]["type"] == "array"
    assert props["tags"]["items"] == {"type": "string"}
    assert "uniqueItems" not in props["tags"]

    assert props["ids"]["type"] == "array"
    assert props["ids"]["items"] == {"type": "integer"}
    assert "uniqueItems" not in props["ids"]

    assert props["scores"]["type"] == "array"
    assert props["scores"]["items"] == {"type": "number"}
    assert "uniqueItems" not in props["scores"]

    assert props["unique_names"]["type"] == "array"
    assert props["unique_names"]["items"] == {"type": "string"}
    assert props["unique_names"]["uniqueItems"] is True

    assert props["mutable_ids"]["type"] == "array"
    assert props["mutable_ids"]["items"] == {"type": "integer"}
    assert props["mutable_ids"]["uniqueItems"] is True

    assert props["queue"]["type"] == "array"
    assert props["queue"]["items"] == {"type": "integer"}
    assert "uniqueItems" not in props["queue"]

    assert props["weights"]["type"] == "object"
    assert props["weights"]["additionalProperties"] == {"type": "number"}

    assert props["grouped"]["type"] == "object"
    assert props["grouped"]["additionalProperties"] == {"type": "array", "items": {"type": "integer"}}

    assert props["ordered"]["type"] == "object"
    assert props["ordered"]["additionalProperties"] == {"type": "boolean"}

    assert props["merged"]["type"] == "object"
    assert props["merged"]["additionalProperties"] == {"type": "integer"}

    assert props["counts"]["type"] == "object"
    assert props["counts"]["additionalProperties"] == {"type": "integer"}

    assert props["typing_aliases"]["type"] == "array"
    assert props["typing_aliases"]["items"] == {"type": "string"}

    assert props["typing_set"]["type"] == "array"
    assert props["typing_set"]["items"] == {"type": "integer"}
    assert props["typing_set"]["uniqueItems"] is True

    assert props["typing_mapping"]["type"] == "object"
    assert props["typing_mapping"]["additionalProperties"] == {"type": "number"}

    assert props["typing_counter"]["type"] == "object"
    assert props["typing_counter"]["additionalProperties"] == {"type": "integer"}

    assert props["payload"]["properties"]["tags"] == {"type": "array", "items": {"type": "string"}}
    assert props["payload"]["properties"]["weights"] == {
        "type": "object",
        "additionalProperties": {"type": "number"},
    }
    assert props["payload"]["properties"]["counts"] == {
        "type": "object",
        "additionalProperties": {"type": "integer"},
    }

    assert props["optional_tags"]["type"] == "array"
    assert props["optional_tags"]["items"] == {"type": "integer"}

    assert props["annotated_map"]["type"] == "object"
    assert props["annotated_map"]["additionalProperties"] == {"type": "boolean"}


def test_callable_to_tool_bare_collection_hints() -> None:
    """Unparametrized collection annotations default items or values cleanly."""

    def accept_bare(
        bare_set: set,  # type: ignore[type-arg]
        bare_frozenset: frozenset,  # type: ignore[type-arg]
        bare_deque: deque,  # type: ignore[type-arg]
        bare_seq: Sequence,  # type: ignore[type-arg]
        bare_iter: Iterable,  # type: ignore[type-arg]
        bare_abstract_set: AbstractSet,  # type: ignore[type-arg]
        bare_mapping: Mapping,  # type: ignore[type-arg]
        bare_mut_mapping: MutableMapping,  # type: ignore[type-arg]
        bare_defaultdict: defaultdict,  # type: ignore[type-arg]
        bare_ordered: OrderedDict,  # type: ignore[type-arg]
        bare_chain: ChainMap,  # type: ignore[type-arg]
        bare_counter: Counter,  # type: ignore[type-arg]
        bare_typing_list: typing.List,  # type: ignore[type-arg]  # noqa: UP006
        bare_typing_dict: typing.Dict,  # type: ignore[type-arg]  # noqa: UP006
        bare_typing_set: typing.AbstractSet,  # type: ignore[type-arg]
    ) -> None:
        """Accept unparametrized collections."""

    props = callable_to_tool(accept_bare)["function"]["parameters"]["properties"]

    for name in ("bare_deque", "bare_seq", "bare_iter", "bare_typing_list"):
        assert props[name]["type"] == "array", name
        assert props[name]["items"] == {"type": "string"}, name
        assert "uniqueItems" not in props[name], name

    for name in ("bare_set", "bare_frozenset", "bare_abstract_set", "bare_typing_set"):
        assert props[name]["type"] == "array", name
        assert props[name]["items"] == {"type": "string"}, name
        assert props[name]["uniqueItems"] is True, name

    for name in (
        "bare_mapping",
        "bare_mut_mapping",
        "bare_defaultdict",
        "bare_ordered",
        "bare_chain",
        "bare_typing_dict",
    ):
        assert props[name]["type"] == "object", name
        assert props[name]["additionalProperties"] == {"type": "string"}, name

    assert props["bare_counter"]["type"] == "object"
    assert props["bare_counter"]["additionalProperties"] == {"type": "integer"}
