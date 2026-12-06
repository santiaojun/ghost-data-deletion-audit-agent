"""Minimal JSON Schema validator for the subset our prompts use.

Supported keywords: type (object, array, string, boolean, integer, number),
properties, required, additionalProperties: false, items, enum. Every model
response is validated here even when the provider also enforces the schema,
so a provider bug or a cached file edited by hand cannot slip through.
"""

from __future__ import annotations

from typing import Any

_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool,
    "integer": int, "number": (int, float),
}


class SchemaError(ValueError):
    pass


def validate(value: Any, schema: dict, path: str = "$") -> None:
    expected = schema.get("type")
    if expected is not None:
        py = _TYPES[expected]
        if isinstance(value, bool) and expected in ("integer", "number"):
            raise SchemaError(f"{path}: expected {expected}, got boolean")
        if not isinstance(value, py):
            raise SchemaError(f"{path}: expected {expected}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaError(f"{path}: missing required property {key!r}")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value) - set(props))
            if extra:
                raise SchemaError(f"{path}: unexpected properties {extra}")
        for key, sub in props.items():
            if key in value:
                validate(value[key], sub, f"{path}.{key}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]")
