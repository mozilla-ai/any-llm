import json
import sys
import typing
from collections.abc import Callable
from dataclasses import dataclass, make_dataclass
from typing import Annotated, Any, Generic, Literal, TypedDict, TypeVar

import pytest
import typing_extensions
from pydantic import BaseModel, JsonValue

from any_llm.tools import callable_to_tool

A = TypeVar("A")
B = TypeVar("B")
P = typing_extensions.ParamSpec("P")
Ts = typing_extensions.TypeVarTuple("Ts")

# `type X = ...` creates typing.TypeAliasType. The typing_extensions class, which Pydantic's JsonValue
# also uses, may be a separate one.
ALIAS_CLASSES = list(
    dict.fromkeys((typing_extensions.TypeAliasType, getattr(typing, "TypeAliasType", typing_extensions.TypeAliasType)))
)

# mypy does not accept a variable as a type argument, so these are typed as Any.
list_of: Any = list
tuple_of: Any = tuple


class Item(BaseModel):
    name: str


class Page(BaseModel, Generic[A]):
    items: list[A]


def _schema(annotation: Any) -> dict[str, Any]:
    """Return the schema callable_to_tool generates for one parameter, without its description."""

    def tool(value: Any) -> None:
        """Take a value."""

    tool.__annotations__["value"] = annotation
    schema: dict[str, Any] = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]
    json.dumps(schema)
    del schema["description"]
    return schema


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
@pytest.mark.parametrize(
    "value",
    [
        int,
        list[str],
        dict[str, int],
        Literal["celsius", "fahrenheit"],
        int | list[int],
        int | None,
        Annotated[list[int], "scores"],
        Item,
        list[Item],
    ],
)
def test_type_alias_uses_the_schema_of_its_value(alias_class: Any, value: Any) -> None:
    alias: Any = alias_class("Alias", value)

    assert _schema(alias) == _schema(value)
    assert _schema(alias) != {"type": "string"}
    assert _schema(list_of[alias]) == _schema(list_of[value])
    assert _schema(alias | None) == _schema(value)


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
def test_type_alias_in_object_fields(alias_class: Any) -> None:
    tags_alias: Any = alias_class("Tags", list[str])

    class Model(BaseModel):
        tags: tags_alias

    @dataclass
    class Data:
        tags: tags_alias

    class Typed(TypedDict):
        tags: tags_alias

    for annotation in (Model, Data, Typed):
        assert _schema(annotation)["properties"] == {"tags": {"type": "array", "items": {"type": "string"}}}


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
def test_generic_type_alias_substitutes_its_arguments(alias_class: Any) -> None:
    same: Any = alias_class("Same", A, type_params=(A,))
    maybe: Any = alias_class("Maybe", A | None, type_params=(A,))
    # The value names the parameters in the opposite order.
    swapped: Any = alias_class("Swapped", tuple_of[B, list_of[A]], type_params=(A, B))
    nested: Any = alias_class("Nested", list_of[swapped[A, bool]], type_params=(A,))
    page: Any = Page
    pages: Any = alias_class("Pages", page[A], type_params=(A,))

    assert _schema(same[int]) == _schema(int)
    assert _schema(maybe[int]) == _schema(int)
    assert _schema(swapped[int, bool]) == _schema(tuple[bool, list[int]])
    assert _schema(nested[int]) == _schema(list[tuple[bool, list[int]]])
    assert _schema(pages[int]) == _schema(Page[int])
    assert _schema(same[same[int]]) == _schema(int)
    assert _schema(nested) == _schema(list[tuple[bool, list[str]]])


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
def test_type_alias_resolves_quoted_names(alias_class: Any) -> None:
    assert _schema(alias_class("Items", list["Item"])) == _schema(list[Item])


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
def test_generic_type_alias_resolves_its_quoted_parameters(alias_class: Any) -> None:
    Element = TypeVar("Element")
    values: Any = alias_class("Values", list_of["Element"], type_params=(Element,))

    assert _schema(values[int]) == _schema(list[int])


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
def test_type_alias_inside_annotated(alias_class: Any) -> None:
    # Annotated is stripped from a parameter before the alias is reached, but not from inside a TypedDict field.
    annotated: Any = list_of[Annotated[alias_class("Tags", list[str]), "metadata"]]

    class Typed(TypedDict):
        tags: annotated

    assert _schema(Typed)["properties"] == {"tags": _schema(list[list[str]])}


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
@pytest.mark.parametrize("name", ["Unavailable", "json.Unavailable", "'Item' | None"])
def test_type_alias_that_cannot_be_evaluated_is_a_string(alias_class: Any, name: str) -> None:
    # For example a name that is imported only under TYPE_CHECKING, or a quoted name local to a function.
    alias: Any = alias_class("Alias", list_of[name])

    class Typed(TypedDict):
        value: alias
        count: int

    assert _schema(alias) == {"type": "string"}
    assert _schema(Typed)["properties"] == {"value": {"type": "string"}, "count": {"type": "integer"}}


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
@pytest.mark.parametrize("name", ["Unavailable", "json.Unavailable", "'Item' | None"])
def test_type_alias_of_a_class_that_cannot_be_evaluated_is_a_string(alias_class: Any, name: str) -> None:
    record: Any = make_dataclass("Record", [("value", name)], namespace={"__module__": __name__})

    assert _schema(alias_class("Alias", record)) == {"type": "string"}
    assert _schema(alias_class("Alias", list_of[record])) == {"type": "string"}


@pytest.mark.parametrize("alias_class", ALIAS_CLASSES)
def test_type_alias_with_variadic_parameters_is_a_string(alias_class: Any) -> None:
    unpacked: Any = typing_extensions.Unpack[Ts]
    handler: Any = alias_class("Handler", Callable[P, int], type_params=(P,))
    row: Any = alias_class("Row", tuple_of[unpacked], type_params=(Ts,))

    assert _schema(handler[int]) == {"type": "string"}
    assert _schema(row[int, str]) == {"type": "string"}


def test_recursive_type_alias_stops_at_an_unconstrained_schema() -> None:
    assert _schema(JsonValue) == {
        "anyOf": [
            {"type": "array", "items": {}},
            {"type": "object", "additionalProperties": {}},
            {"type": "string"},
            {"type": "boolean"},
            {"type": "integer"},
            {"type": "number"},
        ]
    }


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the type statement needs Python 3.12")
def test_type_statement() -> None:
    namespace: dict[str, Any] = {}
    exec(  # noqa: S102
        "type Tags = list[str]\ntype Lazy = list[Unavailable]\ntype Tree[T] = dict[str, Tree[T]] | T\n"
        "type Growing[T] = list[Growing[list[T]]]",
        namespace,
    )

    assert _schema(namespace["Tags"]) == _schema(list[str])
    assert _schema(namespace["Lazy"]) == {"type": "string"}
    assert _schema(namespace["Tree"][int]) == {
        "anyOf": [{"type": "object", "additionalProperties": {}}, {"type": "integer"}]
    }
    # The type arguments grow at every level, so this alias never refers to itself in exactly the same form.
    assert _schema(namespace["Growing"][int])["items"]["type"] == "array"
