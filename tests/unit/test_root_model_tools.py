import inspect
from typing import Any, ClassVar, Generic, TypeVar

import pytest
from pydantic import BaseModel, RootModel, validate_call
from pydantic._internal import _model_construction

from any_llm.tools import callable_to_tool, prepare_tools

T = TypeVar("T")


class Locations(RootModel[list[str]]):
    pass


class Counts(RootModel[list[int]]):
    root: list[int]


class Item(BaseModel):
    name: str


class SearchRequest(BaseModel):
    locations: Locations


class OrdinaryRootField(BaseModel):
    root: list[str]


class Tree(RootModel[list["Tree"]]):
    pass


class Forest(RootModel[dict[str, "Forest"]]):
    pass


class GenericTree(RootModel[list["GenericTree[T]"] | T], Generic[T]):
    pass


class GenericNode(BaseModel, Generic[T]):
    value: T
    children: list["GenericNode[T]"]


def _tool(model: Any) -> Any:
    @validate_call
    def accept(value: model) -> Any:
        """Accept the requested value."""
        return value

    return accept


def _set_older_root_cache(monkeypatch: pytest.MonkeyPatch, model: type[BaseModel], annotation: Any) -> None:
    # Pydantic 2.11 keeps forward references after compiling a working validator.
    monkeypatch.setattr(model.model_fields["root"], "annotation", annotation)
    # Its inherited root hint is already a TypeVar, unlike some newer versions.
    for base in model.__mro__:
        if inspect.get_annotations(base).get("root") == "RootModelRootType":
            monkeypatch.setattr(
                base,
                "__annotations__",
                {**base.__annotations__, "root": RootModel.__pydantic_generic_metadata__["parameters"][0]},
            )


@pytest.mark.parametrize(
    ("model", "value", "expected_schema"),
    [
        (RootModel[int], 3, {"type": "integer"}),
        (RootModel[list[str]], ["Paris"], {"type": "array", "items": {"type": "string"}}),
        (Locations, ["Paris"], {"type": "array", "items": {"type": "string"}}),
        (Counts, [1, 2], {"type": "array", "items": {"type": "integer"}}),
        (RootModel[dict[str, int]], {"Paris": 2}, {"type": "object", "additionalProperties": {"type": "integer"}}),
        (
            RootModel[Item],
            {"name": "Paris"},
            {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        ),
    ],
)
def test_root_model_tool_schema_matches_accepted_input(
    model: type[BaseModel], value: Any, expected_schema: dict[str, Any]
) -> None:
    tool = _tool(model)
    schema = callable_to_tool(tool)
    assert prepare_tools([tool]) == [schema]
    parameter = schema["function"]["parameters"]["properties"]["value"]
    assert parameter == {**expected_schema, "description": f"Parameter value of type {model.__name__}"}
    assert tool(value=value).model_dump() == value


def test_generic_recursive_root_model_does_not_require_object_children() -> None:
    tool = _tool(GenericTree[int])
    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]
    assert parameter["anyOf"] == [{"type": "array", "items": {}}, {"type": "integer"}]
    assert tool(value=[1, [2]]).model_dump() == [1, [2]]


def test_root_model_keeps_an_ordinary_generic_models_recursive_object_schema() -> None:
    tool = _tool(RootModel[GenericNode[int]])
    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]
    assert parameter["properties"] == {
        "value": {"type": "integer"},
        "children": {"type": "array", "items": {"type": "object"}},
    }
    value = {"value": 1, "children": [{"value": 2, "children": []}]}
    assert tool(value=value).model_dump() == value


def test_nested_root_model_tool_schema_matches_accepted_input() -> None:
    tool = _tool(SearchRequest)
    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]
    assert parameter["properties"]["locations"] == {"type": "array", "items": {"type": "string"}}
    assert parameter["required"] == ["locations"]
    assert tool(value={"locations": ["Paris"]}).locations.root == ["Paris"]


def test_ordinary_model_root_field_remains_an_object_property() -> None:
    tool = _tool(OrdinaryRootField)
    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]
    assert parameter["type"] == "object"
    assert parameter["properties"] == {"root": {"type": "array", "items": {"type": "string"}}}
    assert parameter["required"] == ["root"]
    assert tool(value={"root": ["Paris"]}).root == ["Paris"]


@pytest.mark.parametrize(
    ("model", "value", "expected_schema"),
    [
        (Tree, [[], [[]]], {"type": "array", "items": {}}),
        (Forest, {"first": {"second": {}}}, {"type": "object", "additionalProperties": {}}),
    ],
)
def test_recursive_root_model_stops_without_constraining_the_root_type(
    model: type[BaseModel], value: Any, expected_schema: dict[str, Any]
) -> None:
    tool = _tool(model)
    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]
    assert parameter == {**expected_schema, "description": f"Parameter value of type {model.__name__}"}
    assert tool(value=value).model_dump() == value


def test_local_recursive_root_model_keeps_the_users_model_unchanged() -> None:
    class LocalTree(RootModel[list["LocalTree"]]):
        pass

    tool = _tool(LocalTree)
    original_field = LocalTree.model_fields["root"]
    original_annotation = original_field.annotation
    original_core_schema = LocalTree.__pydantic_core_schema__
    original_validator = LocalTree.__pydantic_validator__
    original_serializer = LocalTree.__pydantic_serializer__

    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]

    assert parameter == {
        "type": "array",
        "items": {},
        "description": "Parameter value of type LocalTree",
    }
    assert LocalTree.model_fields["root"] is original_field
    assert original_field.annotation is original_annotation
    assert LocalTree.__pydantic_core_schema__ is original_core_schema
    assert LocalTree.__pydantic_validator__ is original_validator
    assert LocalTree.__pydantic_serializer__ is original_serializer
    assert tool(value=[[], [[]]]).model_dump() == [[], [[]]]


@pytest.mark.parametrize(
    ("model", "cached_annotation", "value", "expected_schema"),
    [
        (Tree, list["Tree"], [[], [[]]], {"type": "array", "items": {}}),
        (Forest, dict[str, "Forest"], {"branch": {}}, {"type": "object", "additionalProperties": {}}),
        (
            GenericTree[int],
            list["GenericTree[T]"] | T,  # type: ignore[valid-type]  # Pydantic 2.11 caches T before substitution.
            [1, [2]],
            {"anyOf": [{"type": "array", "items": {}}, {"type": "integer"}]},
        ),
    ],
)
def test_root_model_with_older_pydantic_field_cache(
    monkeypatch: pytest.MonkeyPatch,
    model: type[BaseModel],
    cached_annotation: Any,
    value: Any,
    expected_schema: dict[str, Any],
) -> None:
    tool = _tool(model)
    original_field = model.model_fields["root"]
    original_validator = model.__pydantic_validator__
    original_serializer = model.__pydantic_serializer__
    original_core_schema = model.__pydantic_core_schema__
    _set_older_root_cache(monkeypatch, model, cached_annotation)

    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]

    assert parameter == {**expected_schema, "description": f"Parameter value of type {model.__name__}"}
    assert model.model_fields["root"] is original_field
    assert original_field.annotation is cached_annotation
    assert model.__pydantic_validator__ is original_validator
    assert model.__pydantic_serializer__ is original_serializer
    assert model.__pydantic_core_schema__ is original_core_schema
    assert tool(value=value).model_dump() == value


@pytest.mark.parametrize("shadow_global", [False, True])
@pytest.mark.parametrize("plain_namespace", [False, True])
def test_root_model_resolves_local_siblings(
    monkeypatch: pytest.MonkeyPatch, shadow_global: bool, plain_namespace: bool
) -> None:
    class Leaf(BaseModel):
        name: str

    class Item(BaseModel):
        count: int

    class LeafRoot(RootModel[list["Leaf"]]):
        pass

    class ItemRoot(RootModel[list["Item"]]):
        pass

    model = ItemRoot if shadow_global else LeafRoot
    tool = _tool(model)
    cached_annotation = list["Item"] if shadow_global else list["Leaf"]
    field = model.model_fields["root"]
    original_core_schema = model.__pydantic_core_schema__
    original_validator = model.__pydantic_validator__
    original_serializer = model.__pydantic_serializer__
    _set_older_root_cache(monkeypatch, model, cached_annotation)
    if plain_namespace:
        # Pydantic 2.0 saves plain local values and has no weak-namespace helper.
        namespace = model.__pydantic_parent_namespace__
        unpack = getattr(_model_construction, "unpack_lenient_weakvaluedict", None)
        if unpack is not None:
            namespace = unpack(namespace)
        monkeypatch.setattr(model, "__pydantic_parent_namespace__", namespace)
        monkeypatch.delattr(_model_construction, "unpack_lenient_weakvaluedict", raising=False)
    original_namespace = model.__pydantic_parent_namespace__

    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]

    name, value, schema_type = ("count", 1, "integer") if shadow_global else ("name", "x", "string")
    assert parameter["type"] == "array"
    assert parameter["items"] == {
        "type": "object",
        "properties": {name: {"type": schema_type}},
        "required": [name],
    }
    assert tool(value=[{name: value}]).model_dump() == [{name: value}]
    assert model.model_fields["root"] is field
    assert field.annotation is cached_annotation
    assert model.__pydantic_core_schema__ is original_core_schema
    assert model.__pydantic_validator__ is original_validator
    assert model.__pydantic_serializer__ is original_serializer
    assert model.__pydantic_parent_namespace__ is original_namespace


def test_root_model_from_an_unregistered_module_resolves_its_local_names(monkeypatch: pytest.MonkeyPatch) -> None:
    class Leaf(BaseModel):
        name: str

    class LeafRoot(RootModel[list["Leaf"]]):
        pass

    tool = _tool(LeafRoot)
    _set_older_root_cache(monkeypatch, LeafRoot, list["Leaf"])
    monkeypatch.setattr(LeafRoot, "__module__", "any_llm_tests_unregistered_module")

    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]

    assert parameter["type"] == "array"
    assert parameter["items"] == {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }


def test_root_model_with_an_unresolvable_cached_annotation_keeps_its_type_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _tool(Tree)
    _set_older_root_cache(monkeypatch, Tree, list["MissingTreeNode"])  # type: ignore[name-defined]  # noqa: F821

    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]

    assert parameter == {"type": "string", "description": "Parameter value of type Tree"}


def test_root_model_resolves_names_from_its_class_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    class LeafModel(BaseModel):
        x: int

    class Wrap(RootModel[list["Leaf"]]):  # type: ignore[name-defined]  # noqa: F821
        Leaf: ClassVar[type[BaseModel]] = LeafModel

    tool = _tool(Wrap)
    _set_older_root_cache(monkeypatch, Wrap, list["Leaf"])  # type: ignore[name-defined]  # noqa: F821

    parameter = callable_to_tool(tool)["function"]["parameters"]["properties"]["value"]

    assert parameter["type"] == "array"
    assert parameter["items"] == {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    assert tool(value=[{"x": 1}]).model_dump() == [{"x": 1}]
