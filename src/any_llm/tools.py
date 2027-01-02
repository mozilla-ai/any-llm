"""Tools utilities for converting Python callables to OpenAI tools format."""

from __future__ import annotations

import dataclasses
import enum
import inspect
import sys
import types as _types
import typing as _typing
from collections import ChainMap, Counter, OrderedDict, defaultdict, deque
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    MutableMapping,
    MutableSequence,
    MutableSet,
    Sequence,
)
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from copy import copy
from datetime import date, datetime, time
from typing import Annotated as _Annotated
from typing import Any, ForwardRef, NewType, TypeVar, get_args, get_origin, get_type_hints
from typing import Literal as _Literal
from typing import NotRequired as _NotRequired
from typing import Required as _Required

from pydantic import AliasChoices, AliasPath, ConfigDict
from pydantic import BaseModel as PydanticBaseModel
from pydantic._internal import _model_construction
from pydantic.fields import FieldInfo
from typing_extensions import ReadOnly as _ReadOnly
from typing_extensions import TypeAliasType as _TypeAliasType
from typing_extensions import is_typeddict as _is_typeddict

# A self-referencing object type would otherwise expand forever. Only the active path is tracked, so a type
# used by sibling fields still expands in each of them.
_EXPANDING_TYPES: ContextVar[frozenset[Any]] = ContextVar("_EXPANDING_TYPES", default=frozenset())

# Pydantic < 2.11 has no validate_by_alias and ignores the key, so aliases stay accepted there.
_PYDANTIC_HAS_VALIDATE_BY_ALIAS = "validate_by_alias" in ConfigDict.__annotations__

# The type statement (Python 3.12+) creates typing's class; typing_extensions may define a separate one.
_TYPE_ALIAS_CLASSES = (_TypeAliasType, getattr(_typing, "TypeAliasType", _TypeAliasType))

# type Tree[T] = list[Tree[list[T]]] refers to itself with new type arguments each time, so it never repeats exactly.
_MAX_ALIAS_NESTING = 5

_SET_COLLECTION_TYPES = (set, frozenset, AbstractSet, MutableSet)
_ARRAY_COLLECTION_TYPES = (list, deque, Sequence, MutableSequence, Collection, Iterable, *_SET_COLLECTION_TYPES)
_MAPPING_COLLECTION_TYPES = (dict, Mapping, MutableMapping, defaultdict, OrderedDict, ChainMap)


def callable_to_tool(func: Callable[..., Any]) -> dict[str, Any]:
    """Convert a Python callable to OpenAI tools format.

    Args:
        func: A Python callable (function) to convert to a tool

    Returns:
        Dictionary in OpenAI tools format

    Raises:
        ValueError: If the function doesn't have proper docstring or type annotations

    Example:
        >>> def get_weather(location: str, unit: str = "celsius") -> str:
        ...     '''Get weather information for a location.'''
        ...     return f"Weather in {location} is sunny, 25°{unit[0].upper()}"
        >>>
        >>> tool = callable_to_tool(get_weather)
        >>> # Returns OpenAI tools format dict

    """
    if not func.__doc__:
        msg = f"Function {func.__name__} must have a docstring"
        raise ValueError(msg)

    sig = inspect.signature(func)
    type_hints = get_type_hints(func)

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        annotated_type = type_hints.get(param_name, str)
        param_schema = _python_type_to_json_schema(annotated_type)

        type_name = getattr(annotated_type, "__name__", str(annotated_type))
        properties[param_name] = {
            **param_schema,
            "description": f"Parameter {param_name} of type {type_name}",
        }

        if param.default == inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": func.__doc__.strip(),
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def _pydantic_input_name(name: str, field_info: FieldInfo, config: Mapping[str, Any]) -> str:
    """Return the key Pydantic accepts for a field on input.

    An AliasPath is only representable when it is a single string key; otherwise the field name is used.
    """
    if _PYDANTIC_HAS_VALIDATE_BY_ALIAS and not config.get("validate_by_alias", True):
        return name
    alias = field_info.validation_alias
    choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
    for choice in choices:
        if isinstance(choice, str):
            return choice
        if isinstance(choice, AliasPath) and len(choice.path) == 1 and isinstance(choice.path[0], str):
            return choice.path[0]
    return name


def _resolved_root_annotation(model: type[PydanticBaseModel], field_info: FieldInfo) -> Any:
    """Resolve older Pydantic's root field annotations without rebuilding the user's model."""
    metadata = model.__pydantic_generic_metadata__
    origin = metadata["origin"]
    parameters = origin.__pydantic_generic_metadata__["parameters"] if origin is not None else ()
    mapping = dict(zip(parameters, metadata["args"], strict=True))
    parent_namespace = model.__pydantic_parent_namespace__ or {}
    # Early Pydantic 2.x saved plain values; later versions wrap weak references.
    unpack = getattr(_model_construction, "unpack_lenient_weakvaluedict", None)
    if unpack is not None:
        parent_namespace = unpack(parent_namespace)
    module = sys.modules.get(model.__module__)
    module_namespace = vars(module) if module is not None else {}
    # Same precedence as names in a class body: class attributes, then enclosing locals, then module globals.
    class_namespace = vars(origin if origin is not None else model)
    namespace: dict[str, Any] = {**module_namespace, **parent_namespace, **class_namespace, model.__name__: model}
    if origin is not None:
        namespace[origin.__name__] = origin
    namespace.update({parameter.__name__: concrete for parameter, concrete in mapping.items()})
    resolved = copy(field_info)
    # The earlier Pydantic 2.x API accepts a single namespace as its second positional argument.
    resolved.apply_typevars_map(mapping, namespace)
    return resolved.annotation


def _resolve_type_alias(python_type: Any) -> Any:
    """Return the type that an alias such as ``type Tags = list[str]`` stands for, with its type arguments applied.

    Returns Any for a value that names something unavailable at runtime, and for an alias that takes a ParamSpec
    or TypeVarTuple.
    """
    alias = get_origin(python_type) or python_type
    if not all(isinstance(parameter, TypeVar) for parameter in alias.__type_params__):
        return Any
    try:
        # A quoted name in the value is a type parameter or belongs to the module that defines the alias.
        holder = type(
            alias.__name__, (), {"__annotations__": {"value": alias.__value__}, "__module__": alias.__module__}
        )
        type_parameters = {parameter.__name__: parameter for parameter in alias.__type_params__}
        value = get_type_hints(holder, localns=type_parameters)["value"]
    except (NameError, AttributeError, TypeError):
        return Any
    resolved = FieldInfo(annotation=value)
    resolved.apply_typevars_map(dict(zip(alias.__type_params__, get_args(python_type), strict=False)), None)
    return resolved.annotation


def _python_type_to_json_schema(python_type: Any) -> dict[str, Any]:
    """Convert Python type annotation to a JSON Schema for a parameter.

    Supported mappings (subset tailored for LLM tool schemas):
    - Primitives: str/int/float/bool -> string/integer/number/boolean
    - NewType -> schema of its underlying type
    - type alias (type X = ...) -> schema of its value, with the type arguments of a generic alias applied
    - bytes -> string with contentEncoding base64
    - datetime/date/time -> string with format date-time/date/time
    - list[T] / deque[T] / Sequence[T] / MutableSequence[T] / Collection[T] / Iterable[T] /
      set[T] / frozenset[T] / AbstractSet[T] / MutableSet[T] -> array with items=schema(T)
      - set, frozenset, AbstractSet and MutableSet include uniqueItems=true
      - unparametrized forms default items to string
    - dict[K,V] / Mapping[K,V] / MutableMapping[K,V] / defaultdict[K,V] / OrderedDict[K,V] /
      ChainMap[K,V] -> object with additionalProperties=schema(V)
      - unparametrized forms default additionalProperties to string
    - Counter[K] / Counter -> object with additionalProperties=integer
    - tuple[T1, T2, ...] -> array with prefixItems per element and min/maxItems
    - tuple[T, ...] -> array with items=schema(T)
    - Union[X, Y] and X | Y -> anyOf=[schema(X), schema(Y)] (without top-level type)
    - Optional[T] (Union[T, None]) -> schema(T) (nullability not encoded)
    - Literal[...]/Enum -> enum with appropriate type inference when uniform; Enum members in a
      Literal are listed by value
    - TypedDict -> object with properties/required per annotations; Required/NotRequired/ReadOnly
      qualifiers are unwrapped
    - dataclass/Pydantic BaseModel -> object with nested properties inferred from fields, including InitVar inputs;
      Pydantic fields are named the way Pydantic validates them (see _pydantic_input_name), and
      a parametrized generic model (Page[Item]) uses its type arguments
    - Pydantic RootModel -> schema of its root type, without a wrapping root property
    - A TypedDict, dataclass or model that references itself, directly or through another type,
      becomes a bare object at the point of recursion; a RootModel or type alias becomes an
      unconstrained schema there because it need not be an object
    """
    unwrapped = get_args(python_type)[0] if get_origin(python_type) is _Annotated else python_type
    # Pydantic leaves this private placeholder where a parametrized generic model refers back to itself.
    if type(unwrapped).__name__ == "PydanticRecursiveRef":
        # The placeholder carries only a ref. Match its target so a normal model nested inside a
        # RootModel still stops at an object, while a recursive root can hold any JSON type.
        for model in _EXPANDING_TYPES.get():
            if not (inspect.isclass(model) and issubclass(model, PydanticBaseModel) and model.__pydantic_root_model__):
                continue
            core_schema = model.__pydantic_core_schema__
            target = core_schema["schema"] if core_schema["type"] == "definitions" else core_schema
            if unwrapped.type_ref in (target.get("ref"), target.get("schema_ref")):
                return {}
        return {"type": "object"}
    alias = get_origin(unwrapped) or unwrapped
    if isinstance(alias, _TYPE_ALIAS_CLASSES):
        expanding = _EXPANDING_TYPES.get()
        nesting = sum(get_origin(active) is alias for active in expanding)
        if unwrapped in expanding or nesting == _MAX_ALIAS_NESTING:
            return {}
        token = _EXPANDING_TYPES.set(expanding | {unwrapped})
        try:
            return _python_type_to_json_schema(_resolve_type_alias(unwrapped))
        except (NameError, AttributeError, TypeError):
            # A field of the aliased class cannot be evaluated, like an alias value in _resolve_type_alias.
            return _python_type_to_json_schema(Any)
        finally:
            _EXPANDING_TYPES.reset(token)
    if not _is_typeddict(unwrapped) and not (
        inspect.isclass(unwrapped) and (dataclasses.is_dataclass(unwrapped) or issubclass(unwrapped, PydanticBaseModel))
    ):
        return _type_to_json_schema(python_type)
    expanding = _EXPANDING_TYPES.get()
    if unwrapped in expanding:
        if (
            inspect.isclass(unwrapped)
            and issubclass(unwrapped, PydanticBaseModel)
            and unwrapped.__pydantic_root_model__
        ):
            return {}
        return {"type": "object"}
    token = _EXPANDING_TYPES.set(expanding | {unwrapped})
    try:
        return _type_to_json_schema(python_type)
    finally:
        _EXPANDING_TYPES.reset(token)


def _type_to_json_schema(python_type: Any) -> dict[str, Any]:
    origin = get_origin(python_type)
    args = get_args(python_type)

    if _Annotated is not None and origin is _Annotated and len(args) >= 1:
        python_type = args[0]
        origin = get_origin(python_type)
        args = get_args(python_type)

    if isinstance(python_type, NewType):
        return _python_type_to_json_schema(python_type.__supertype__)

    if python_type is Any:
        return {"type": "string"}

    primitive_map = {str: "string", int: "integer", float: "number", bool: "boolean"}
    if python_type in primitive_map:
        return {"type": primitive_map[python_type]}

    if python_type is bytes:
        return {"type": "string", "contentEncoding": "base64"}
    if python_type is datetime:
        return {"type": "string", "format": "date-time"}
    if python_type is date:
        return {"type": "string", "format": "date"}
    if python_type is time:
        return {"type": "string", "format": "time"}

    if origin is _Literal:
        # Literal[Color.RED] holds the Enum member; the model sends (and the schema must list) its value.
        literal_values = [v.value if isinstance(v, enum.Enum) else v for v in args]
        schema_lit: dict[str, Any] = {"enum": literal_values}
        if all(isinstance(v, bool) for v in literal_values):
            schema_lit["type"] = "boolean"
        elif all(isinstance(v, str) for v in literal_values):
            schema_lit["type"] = "string"
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in literal_values):
            schema_lit["type"] = "integer"
        elif all(isinstance(v, int | float) and not isinstance(v, bool) for v in literal_values):
            schema_lit["type"] = "number"
        return schema_lit

    if inspect.isclass(python_type) and issubclass(python_type, enum.Enum):
        enum_values = [e.value for e in python_type]
        value_types = {type(v) for v in enum_values}
        schema: dict[str, Any] = {"enum": enum_values}
        if value_types == {str}:
            schema["type"] = "string"
        elif value_types == {int}:
            schema["type"] = "integer"
        elif value_types <= {int, float}:
            schema["type"] = "number"
        elif value_types == {bool}:
            schema["type"] = "boolean"
        return schema

    if _is_typeddict(python_type):
        annotations = _resolve_typed_dict_annotations(python_type)
        required_keys = set(getattr(python_type, "__required_keys__", set()))
        td_properties: dict[str, Any] = {}
        td_required: list[str] = []
        for field_name, annotation in annotations.items():
            field_type, explicitly_required = _unwrap_typed_dict_field(annotation)
            td_properties[field_name] = _python_type_to_json_schema(field_type)
            # __required_keys__ is computed before postponed annotations are resolved, so an explicit
            # Required/NotRequired qualifier takes precedence over it.
            if explicitly_required is None:
                explicitly_required = field_name in required_keys
            if explicitly_required:
                td_required.append(field_name)
        schema_td: dict[str, Any] = {
            "type": "object",
            "properties": td_properties,
        }
        if td_required:
            schema_td["required"] = td_required
        return schema_td

    if inspect.isclass(python_type) and dataclasses.is_dataclass(python_type):
        type_hints = get_type_hints(python_type)
        # Pydantic dataclasses keep their FieldInfo (aliases, defaults) here, not on the stdlib field.
        dc_pydantic_fields: dict[str, FieldInfo] = getattr(python_type, "__pydantic_fields__", {})
        dc_config: Mapping[str, Any] = getattr(python_type, "__pydantic_config__", {})
        dc_properties: dict[str, Any] = {}
        dc_required: list[str] = []
        # fields() omits both InitVars and ClassVars. Only the former are constructor inputs.
        stored_fields = {field.name for field in dataclasses.fields(python_type)}
        for field in python_type.__dataclass_fields__.values():
            if not field.init:
                continue
            field_type = type_hints.get(field.name, Any)
            if field_type is dataclasses.InitVar:
                field_type = Any
            elif isinstance(field_type, dataclasses.InitVar):
                field_type = _resolve_initvar_annotation(python_type, field, field_type.type)
            elif field.name not in stored_fields:
                continue
            dc_field_info = dc_pydantic_fields.get(field.name)
            if dc_field_info is not None:
                dc_name = _pydantic_input_name(field.name, dc_field_info, dc_config)
                dc_is_required = dc_field_info.is_required()
            else:
                dc_name = field.name
                dc_is_required = (
                    field.default is dataclasses.MISSING
                    and getattr(field, "default_factory", dataclasses.MISSING) is dataclasses.MISSING
                )
            dc_properties[dc_name] = _python_type_to_json_schema(field_type)
            if dc_is_required:
                dc_required.append(dc_name)
        schema_dc: dict[str, Any] = {"type": "object", "properties": dc_properties}
        if dc_required:
            schema_dc["required"] = dc_required
        return schema_dc

    if inspect.isclass(python_type) and issubclass(python_type, PydanticBaseModel):
        model_fields = getattr(python_type, "model_fields", {})
        try:
            model_type_hints = get_type_hints(python_type)
        except NameError:
            # A model defined inside a function can name another class from that function, which
            # get_type_hints cannot find. Pydantic has already resolved those fields, so use them.
            model_type_hints = {name: field_info.annotation for name, field_info in model_fields.items()}
            # A field Pydantic has not resolved either would only become a string schema, so keep the error.
            if any(_has_forward_reference(annotation) for annotation in model_type_hints.values()):
                raise
        pd_properties: dict[str, Any] = {}
        pd_required: list[str] = []
        for name, field_info in model_fields.items():
            field_type = model_type_hints.get(name, Any)
            # The hints of a parametrized generic model still name its type variables; Pydantic holds the
            # substituted type on the field. A forward reference it has not resolved is only resolved in the hints.
            if _names_type_variable(field_type) and not _has_forward_reference(field_info.annotation):
                field_type = field_info.annotation
            if python_type.__pydantic_root_model__:
                if _has_forward_reference(field_info.annotation):
                    resolved = _resolved_root_annotation(python_type, field_info)
                    if not _has_forward_reference(resolved):
                        field_type = resolved
                return _python_type_to_json_schema(field_type)
            schema_name = _pydantic_input_name(name, field_info, python_type.model_config)
            pd_properties[schema_name] = _python_type_to_json_schema(field_type)
            is_required = getattr(field_info, "is_required", None)
            if callable(is_required) and is_required():
                pd_required.append(schema_name)
        schema_pd: dict[str, Any] = {"type": "object", "properties": pd_properties}
        if pd_required:
            schema_pd["required"] = pd_required
        return schema_pd

    collection_type = origin if origin is not None else python_type
    if collection_type in _ARRAY_COLLECTION_TYPES:
        item_type = args[0] if args else Any
        item_schema = _python_type_to_json_schema(item_type)
        schema_arr: dict[str, Any] = {"type": "array", "items": item_schema}
        if collection_type in _SET_COLLECTION_TYPES:
            schema_arr["uniqueItems"] = True
        return schema_arr
    if origin is tuple:
        if not args:
            return {"type": "array", "items": {"type": "string"}}
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": _python_type_to_json_schema(args[0])}
        prefix_items = [_python_type_to_json_schema(a) for a in args]
        return {
            "type": "array",
            "prefixItems": prefix_items,
            "minItems": len(prefix_items),
            "maxItems": len(prefix_items),
        }

    if collection_type is Counter:
        return {"type": "object", "additionalProperties": {"type": "integer"}}

    if collection_type in _MAPPING_COLLECTION_TYPES:
        value_type = args[1] if len(args) >= 2 else Any
        value_schema = _python_type_to_json_schema(value_type)
        return {"type": "object", "additionalProperties": value_schema}

    typing_union = getattr(__import__("typing"), "Union", None)
    if origin in (typing_union, _types.UnionType):
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) > 1:
            schemas = [_python_type_to_json_schema(arg) for arg in non_none_args]
            # Not oneOf: branches can overlap (int and float, str and datetime), and oneOf
            # rejects a value that matches more than one branch.
            return {"anyOf": schemas}
        if non_none_args:
            return _python_type_to_json_schema(non_none_args[0])
        return {"type": "string"}

    return {"type": "string"}


def _names_type_variable(python_type: Any) -> bool:
    """Whether a type hint names a type variable, directly or through a generic model left unparametrized."""
    if isinstance(python_type, TypeVar):
        return True
    # BaseModel itself carries no generic metadata; only its subclasses do.
    if inspect.isclass(python_type) and issubclass(python_type, PydanticBaseModel):
        return python_type is not PydanticBaseModel and bool(python_type.__pydantic_generic_metadata__["parameters"])
    return any(_names_type_variable(arg) for arg in get_args(python_type))


def _has_forward_reference(python_type: Any) -> bool:
    """Whether a field annotation holds a forward reference that Pydantic has not resolved."""
    if isinstance(python_type, str | ForwardRef):
        return True
    origin = get_origin(python_type)
    if origin is _Literal:
        return False
    args = get_args(python_type)
    # The metadata of Annotated is not a type, so a string there is not a forward reference.
    if origin is _Annotated:
        args = args[:1]
    return any(_has_forward_reference(arg) for arg in args)


def _resolve_initvar_annotation(cls: type[Any], field: dataclasses.Field[Any], annotation: Any) -> Any:
    """Resolve references inside InitVar, which get_type_hints leaves wrapped."""
    if not _has_forward_reference(annotation):
        return annotation
    # An inherited field may refer to names local to its declaring class or module.
    owner = next(
        base for base in reversed(cls.__mro__) if getattr(base, "__dataclass_fields__", {}).get(field.name) is field
    )
    holder = type(owner.__name__, (), {"__annotations__": {field.name: annotation}, "__module__": owner.__module__})
    try:
        return get_type_hints(holder, localns=dict(vars(owner)))[field.name]
    except NameError:
        return annotation


def _resolve_typed_dict_annotations(typed_dict: Any) -> dict[str, Any]:
    """Resolve a TypedDict's field annotations, keeping the raw annotation for any field that can't be resolved."""
    try:
        return get_type_hints(typed_dict, include_extras=True)
    except NameError:
        pass
    # Names imported only under TYPE_CHECKING make get_type_hints fail for the whole class, so resolve
    # each field on its own through a stand-in class that evaluates in the TypedDict's module.
    annotations: dict[str, Any] = {}
    for field_name, annotation in (getattr(typed_dict, "__annotations__", {}) or {}).items():
        holder = type(
            typed_dict.__name__, (), {"__annotations__": {field_name: annotation}, "__module__": typed_dict.__module__}
        )
        try:
            annotations[field_name] = get_type_hints(holder, include_extras=True)[field_name]
        except NameError:
            annotations[field_name] = annotation
    return annotations


def _unwrap_typed_dict_field(annotation: Any) -> tuple[Any, bool | None]:
    """Strip Annotated/ReadOnly/Required/NotRequired from a TypedDict field.

    Returns the underlying type and True/False when Required/NotRequired is present, None otherwise.
    """
    explicitly_required: bool | None = None
    while True:
        origin = get_origin(annotation)
        if origin in (_Annotated, _ReadOnly, _Required, _NotRequired):
            if origin is _Required:
                explicitly_required = True
            elif origin is _NotRequired:
                explicitly_required = False
            annotation = get_args(annotation)[0]
        else:
            return annotation, explicitly_required


def _flatten_responses_tool(tool: Any) -> Any:
    """Flatten a chat-format function tool for the Responses API, which takes function tools flat."""
    if isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return {"type": "function", **tool["function"]}
    return tool


def prepare_tools(
    tools: list[dict[str, Any] | Callable[..., Any] | Any], built_in_tools: list[Any] | None = None
) -> list[dict[str, Any] | Any]:
    """Prepare tools for completion API by converting callables to OpenAI format.

    Args:
        tools: List of tools, can be mix of callables and already formatted tool dicts
        built_in_tools: Optional list of built-in tool instances to include as-is
            For example, in `gemini` provider, you can pass `types.Tool(google_search=types.GoogleSearch())`.

    Returns:
        List of tools in OpenAI format

    Example:
        >>> def add(a: int, b: int) -> int:
        ...     '''Add two numbers.'''
        ...     return a + b
        >>>
        >>> tools = prepare_tools([add])
        >>> # Returns list of OpenAI format tool dicts

    """
    prepared_tools = []

    for tool in tools:
        if built_in_tools and any(isinstance(tool, b) for b in built_in_tools):
            prepared_tools.append(tool)
        elif callable(tool):
            prepared_tools.append(callable_to_tool(tool))
        elif isinstance(tool, dict):
            prepared_tools.append(tool)
        else:
            msg = f"Tool must be callable or dict, got {type(tool)}"
            raise ValueError(msg)

    return prepared_tools
