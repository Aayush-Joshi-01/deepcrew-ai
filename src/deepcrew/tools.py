"""Turning Python functions into tools a model can call."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from types import NoneType, UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from deepcrew.types import ToolDef

# Google-style "    param_name (type): description"
_PARAM_DOC = re.compile(r"^[ \t]{4,8}(\w+)(?:[ \t]*\([^)\n]*\))?:[ \t]*(\S.*)$", re.MULTILINE)
_PRIMITIVES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    bytes: "string",
}


def tool(
    fn: Callable | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Callable:
    """
    Decorator to register a Python function as an agent tool.

    Can be used with or without arguments::

        @tool
        def search_web(query: str, max_results: int = 5) -> str:
            "Search the web and return results."
            ...

        @tool(name="web_search", description="Search the internet")
        def search_web(query: str) -> str:
            ...
    """

    def decorator(f: Callable) -> Callable:
        vars(f).update(
            _is_tool=True,
            _tool_name=name or f.__name__,
            _tool_description=description or _first_docline(f),
        )
        return f

    if fn is not None:
        return decorator(fn)
    return decorator


def fn_to_tool_def(fn: Callable) -> ToolDef:
    """Convert a Python function (optionally decorated with @tool) to a ToolDef.

    Generates a JSON Schema for the function parameters from type hints.
    Supports: str, int, float, bool, list, dict, Optional, Union, Literal, None.
    """
    try:
        hints = get_type_hints(fn)
    except Exception:  # pylint: disable=broad-exception-caught  # unresolvable hints
        hints = {}

    sig = inspect.signature(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []
    param_docs = _parse_param_docs(fn)

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls", "return"):
            continue
        hint = hints.get(param_name, str)
        schema = _type_to_jsonschema(hint)
        doc = param_docs.get(param_name, "")
        if doc:
            schema["description"] = doc
        properties[param_name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return ToolDef(
        name=getattr(fn, "_tool_name", fn.__name__),
        description=getattr(fn, "_tool_description", _first_docline(fn)),
        parameters={"type": "object", "properties": properties, "required": required},
        _callable=fn,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _first_docline(fn: Callable) -> str:
    return (fn.__doc__ or "").strip().split("\n")[0].strip()


def _parse_param_docs(fn: Callable) -> dict[str, str]:
    """Extract parameter descriptions from Google-style or plain docstrings."""
    doc = fn.__doc__ or ""
    result: dict[str, str] = {}
    # Google-style: "    param_name (type): description"
    for match in _PARAM_DOC.finditer(doc):
        result[match.group(1)] = match.group(2).strip()
    return result


def _type_to_jsonschema(hint: Any) -> dict[str, Any]:
    """Recursively convert Python type hints to a JSON Schema dict."""
    if hint is NoneType:
        return {"type": "null"}
    origin = get_origin(hint)
    if origin in (Union, UnionType):
        return _union_schema(get_args(hint))
    if origin in (Literal, list, dict):
        return _generic_schema(origin, get_args(hint))
    if hint is Any:
        return {}
    # Unrecognized types are described as strings.
    return {"type": _PRIMITIVES.get(hint, "string")}


def _union_schema(args: tuple[Any, ...]) -> dict[str, Any]:
    """``Optional[X]`` widens X's type with null; other unions become ``anyOf``."""
    non_none = [a for a in args if a is not NoneType]
    if len(non_none) != 1:
        return {"anyOf": [_type_to_jsonschema(a) for a in args]}
    schema = _type_to_jsonschema(non_none[0])
    existing = schema.get("type")
    if NoneType in args and existing:
        types = existing if isinstance(existing, list) else [existing]
        if "null" not in types:
            schema["type"] = [*types, "null"]
    return schema


def _generic_schema(origin: Any, args: tuple[Any, ...]) -> dict[str, Any]:
    if origin is Literal:
        return {"enum": list(args)}
    if origin is list:
        return {"type": "array", "items": _type_to_jsonschema(args[0]) if args else {}}
    values = _type_to_jsonschema(args[1]) if len(args) > 1 else {}
    return {"type": "object", "additionalProperties": values}
