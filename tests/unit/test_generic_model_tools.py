from typing import Annotated, Any, Generic, Literal, TypeVar, get_args

import pytest
from pydantic import BaseModel, Field

from any_llm import tools
from any_llm.tools import callable_to_tool

T = TypeVar("T")

ITEM_SCHEMA = {
    "type": "object",
    "properties": {"sku": {"type": "string"}, "quantity": {"type": "integer"}},
    "required": ["sku", "quantity"],
}


class Item(BaseModel):
    sku: str
    quantity: int


class Page(BaseModel, Generic[T]):
    items: list[T]
    cursor: T | None = None
    total: int


class ItemPage(Page[Item]):
    pass


class Envelope(BaseModel, Generic[T]):
    page: Page[T]


class Tree(BaseModel, Generic[T]):
    value: T
    children: list["Tree[T]"] = Field(default_factory=list)
    parent: "Tree[T] | None" = None


class Shipment(BaseModel, Generic[T]):
    route: tuple[T, "Depot"]


class Parcel(BaseModel, Generic[T]):
    route: "tuple[T, Depot]"


IntShipment = Shipment[int]
IntParcel = Parcel[int]


class Depot(BaseModel):
    name: str


class Message(BaseModel):
    kind: str
    payload: BaseModel


def _schema(model: Any) -> dict[str, Any]:
    def accept(item: model) -> None:
        """Accept a model."""

    result: dict[str, Any] = callable_to_tool(accept)["function"]["parameters"]["properties"]["item"]
    return result


@pytest.mark.parametrize(
    ("model", "item_schema"),
    [
        (Page[Item], ITEM_SCHEMA),
        (ItemPage, ITEM_SCHEMA),
        (Page[int], {"type": "integer"}),
        (Page[Literal["a", "b"]], {"enum": ["a", "b"], "type": "string"}),
        (Page[Annotated[int, "count"]], {"type": "integer"}),
    ],
)
def test_parametrized_generic_model_fields_use_the_type_arguments(model: type, item_schema: dict[str, Any]) -> None:
    schema = _schema(model)
    assert schema["properties"] == {
        "items": {"type": "array", "items": item_schema},
        "cursor": item_schema,
        "total": {"type": "integer"},
    }
    assert schema["required"] == ["items", "total"]


def test_generic_model_nested_in_a_generic_model_uses_the_type_argument() -> None:
    page = _schema(Envelope[int])["properties"]["page"]
    assert page["properties"]["items"] == {"type": "array", "items": {"type": "integer"}}
    assert page["properties"]["cursor"] == {"type": "integer"}


def test_self_referencing_generic_model_stops_at_the_cycle() -> None:
    schema = _schema(Tree[int])
    assert schema["properties"] == {
        "value": {"type": "integer"},
        "children": {"type": "array", "items": {"type": "object"}},
        "parent": {"type": "object"},
    }
    assert schema["required"] == ["value"]


def test_unparametrized_generic_model_fields_fall_back_to_string() -> None:
    schema = _schema(Page)
    assert schema["properties"]["items"] == {"type": "array", "items": {"type": "string"}}
    assert schema["properties"]["cursor"] == {"type": "string"}


@pytest.mark.parametrize("model", [IntShipment, IntParcel])
def test_generic_field_with_an_unresolved_forward_reference_reads_the_type_hints(model: type[BaseModel]) -> None:
    assert Depot not in get_args(model.model_fields["route"].annotation)
    assert _schema(model)["properties"]["route"]["prefixItems"][1] == {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }


def test_field_typed_as_the_base_model_class_stays_an_empty_object() -> None:
    assert _schema(Message)["properties"]["payload"] == {"type": "object", "properties": {}}


def _local_model() -> type[BaseModel]:
    class Leaf(BaseModel):
        x: int

    class Node(BaseModel):
        leaf: "Leaf"

    Node.model_rebuild(_types_namespace={"Leaf": Leaf})
    return Node


def test_generic_model_of_a_model_defined_in_a_function_uses_its_resolved_fields() -> None:
    node: Any = _local_model()
    leaf = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    node_schema = {"type": "object", "properties": {"leaf": leaf}, "required": ["leaf"]}
    assert _schema(Page[node])["properties"]["items"] == {"type": "array", "items": node_schema}


def _partly_resolved_local_model() -> type[BaseModel]:
    class Leaf(BaseModel):
        x: int

    class Node(BaseModel):
        leaf: "Leaf"
        other: "Missing"  # type: ignore[name-defined]  # noqa: F821

    return Node


def test_model_defined_in_a_function_with_an_unresolved_field_still_raises() -> None:
    node: Any = _partly_resolved_local_model()
    with pytest.raises(NameError):
        _schema(Page[node])
    assert tools._EXPANDING_TYPES.get() == frozenset()
