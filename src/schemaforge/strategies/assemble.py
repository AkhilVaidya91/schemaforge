"""Write field values into the JSON skeleton."""
from __future__ import annotations

from typing import Any


def allows_null(schema: dict) -> bool:
    t = schema.get("type")
    if t == "null" or (isinstance(t, list) and "null" in t):
        return True
    if None in (schema.get("enum") or []):
        return True
    for kw in ("anyOf", "oneOf"):
        for o in schema.get(kw) or []:
            if isinstance(o, dict) and allows_null(o):
                return True
    return False


def nullable_schema(schema: dict) -> dict:
    """Field-wise decoding of an optional field: let the model answer null."""
    if allows_null(schema):
        return schema
    return {"anyOf": [schema, {"type": "null"}]}


def assemble(values: list[tuple[tuple[str, ...], Any, dict, bool]]) -> dict:
    """values: (keys, value, field schema, required). Null for a non-nullable field = key omitted."""
    out: dict = {}
    for keys, value, schema, required in values:
        if value is None and not allows_null(schema):
            continue
        if not keys:
            return value  # the schema root itself is a leaf
        d = out
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
    return out
