"""JSON Schema -> node graph used by the byte-level JSON state machine.

Supported while decoding: the seven JSON types and type lists, properties/required
(declared order, optional keys skippable, no extra keys), enum/const, anyOf/oneOf over
simple types, items/minItems/maxItems, minLength/maxLength, non-recursive $ref/$defs.
Checked only after generation: pattern, minimum/maximum, format.
Not supported (raises UnsupportedSchemaError): recursive schemas, patternProperties,
if/then/else, not, prefixItems/tuple items, dependent* keywords.
"""
from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass, field
from typing import Any

UNSUPPORTED_KEYWORDS = (
    "patternProperties",
    "if",
    "then",
    "else",
    "not",
    "prefixItems",
    "dependentSchemas",
    "dependencies",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contains",
)
POST_CHECK_KEYWORDS = (
    "pattern",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "format",
    "uniqueItems",
    "minProperties",
    "maxProperties",
)

NUMBER_FIRST = frozenset(b"-0123456789")


class UnsupportedSchemaError(ValueError):
    """The schema uses a feature the constrained decoder cannot enforce."""


_ids = itertools.count()


@dataclass(eq=False)
class Node:
    id: int = field(default_factory=lambda: next(_ids), init=False)
    kind = "node"

    def first_bytes(self) -> frozenset[int]:
        raise NotImplementedError

    def __hash__(self) -> int:  # identity hash: nodes are used inside FSM state keys
        return self.id

    def __repr__(self) -> str:
        return f"<{type(self).__name__}#{self.id}>"


@dataclass(eq=False, repr=False)
class StringNode(Node):
    min_len: int = 0
    max_len: int | None = None
    kind = "string"

    def first_bytes(self):
        return frozenset(b'"')


@dataclass(eq=False, repr=False)
class NumberNode(Node):
    integer: bool = False
    kind = "number"

    def first_bytes(self):
        return NUMBER_FIRST


@dataclass(eq=False, repr=False)
class LiteralsNode(Node):
    """enum / const / boolean / null: a finite set of compact JSON texts."""

    values: list[bytes] = field(default_factory=list)
    kind = "literals"

    def first_bytes(self):
        return frozenset(v[0] for v in self.values)


@dataclass(eq=False, repr=False)
class ObjectNode(Node):
    props: list[tuple[str, Node]] = field(default_factory=list)
    required: frozenset[str] = frozenset()
    key_bytes: list[bytes] = field(default_factory=list)
    req_flags: list[bool] = field(default_factory=list)
    kind = "object"

    def __post_init__(self):
        self.key_bytes = [json.dumps(k, ensure_ascii=False).encode("utf-8") for k, _ in self.props]
        self.req_flags = [k in self.required for k, _ in self.props]
        # allowed[i] = prop indices that may come next when the next unused index is i
        self.allowed: list[tuple[int, ...]] = []
        self.can_close: list[bool] = []
        n = len(self.props)
        for i in range(n + 1):
            opts = []
            closable = True
            for j in range(i, n):
                opts.append(j)
                if self.req_flags[j]:
                    closable = False
                    break
            self.allowed.append(tuple(opts))
            self.can_close.append(closable)

    def first_bytes(self):
        return frozenset(b"{")


@dataclass(eq=False, repr=False)
class ArrayNode(Node):
    items: Node | None = None
    min_items: int = 0
    max_items: int | None = None
    kind = "array"

    def first_bytes(self):
        return frozenset(b"[")


@dataclass(eq=False, repr=False)
class UnionNode(Node):
    by_first: dict[int, Node] = field(default_factory=dict)
    options: list[Node] = field(default_factory=list)
    kind = "union"

    def first_bytes(self):
        return frozenset(self.by_first)


def _lit(v: Any) -> bytes:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class _Compiler:
    def __init__(self, root: dict, max_string_chars: int | None):
        self.root = root
        self.max_string_chars = max_string_chars
        self.ref_stack: list[str] = []

    # -- helpers -----------------------------------------------------------
    def resolve_ref(self, ref: str) -> dict:
        if not ref.startswith("#"):
            raise UnsupportedSchemaError(f"remote $ref not supported: {ref}")
        node: Any = self.root
        for part in ref.lstrip("#").split("/"):
            if not part:
                continue
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, list):
                node = node[int(part)]
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                raise UnsupportedSchemaError(f"unresolvable $ref: {ref}")
        if not isinstance(node, (dict, bool)):
            raise UnsupportedSchemaError(f"$ref does not point at a schema: {ref}")
        return node

    def merge_allof(self, s: dict) -> dict:
        parts = s.get("allOf") or []
        base = {k: v for k, v in s.items() if k != "allOf"}
        for p in parts:
            if p is True:
                continue
            if p is False:
                raise UnsupportedSchemaError("allOf containing false")
            if "$ref" in p:
                p = self.deref(p)
            p = self.merge_allof(p) if "allOf" in p else p
            for k, v in p.items():
                if k == "properties":
                    base.setdefault("properties", {})
                    base["properties"] = {**base["properties"], **v}
                elif k == "required":
                    base["required"] = list(dict.fromkeys(list(base.get("required", [])) + list(v)))
                elif k not in base:
                    base[k] = v
        return base

    def deref(self, s: dict) -> dict:
        ref = s["$ref"]
        if ref in self.ref_stack:
            raise UnsupportedSchemaError(f"recursive schema via {ref}")
        target = self.resolve_ref(ref)
        if target is True:
            target = {}
        extra = {k: v for k, v in s.items() if k != "$ref"}
        merged = dict(target)
        merged.update(extra)
        return merged

    # -- compile -----------------------------------------------------------
    def compile(self, s: Any) -> Node:
        if s is True or s == {}:
            return self.any_scalar()
        if s is False:
            raise UnsupportedSchemaError("schema 'false' admits no value")
        if not isinstance(s, dict):
            raise UnsupportedSchemaError(f"not a schema: {s!r}")
        if "$ref" in s:
            ref = s["$ref"]
            target = self.deref(s)  # raises if `ref` is already being expanded (recursion)
            self.ref_stack.append(ref)
            try:
                return self.compile(target)
            finally:
                self.ref_stack.pop()
        for kw in UNSUPPORTED_KEYWORDS:
            if kw in s:
                raise UnsupportedSchemaError(f"keyword not supported: {kw}")
        if "allOf" in s:
            return self.compile(self.merge_allof(s))
        if "const" in s:
            return LiteralsNode(values=[_lit(s["const"])])
        if "enum" in s:
            vals = list(dict.fromkeys(_lit(v) for v in s["enum"]))
            if not vals:
                raise UnsupportedSchemaError("empty enum")
            return LiteralsNode(values=vals)
        for kw in ("anyOf", "oneOf"):
            if kw in s:
                base = {k: v for k, v in s.items() if k not in (kw,)}
                opts = []
                for o in s[kw]:
                    if isinstance(o, dict) and "$ref" not in o:
                        opts.append(self.compile({**base, **o}))
                    else:
                        opts.append(self.compile(o))
                return make_union(opts)
        t = s.get("type")
        if isinstance(t, list):
            opts = [self.compile({**s, "type": tt}) for tt in t]
            return make_union(opts)
        if t is None:
            # infer from keywords
            if "properties" in s or "required" in s or "additionalProperties" in s:
                t = "object"
            elif "items" in s:
                t = "array"
            else:
                return self.any_scalar()
        if t == "string":
            mx = s.get("maxLength")
            if self.max_string_chars is not None:
                mx = self.max_string_chars if mx is None else min(mx, max(self.max_string_chars, s.get("minLength", 0)))
            return StringNode(min_len=int(s.get("minLength", 0)), max_len=None if mx is None else int(mx))
        if t == "integer":
            return NumberNode(integer=True)
        if t == "number":
            return NumberNode(integer=False)
        if t == "boolean":
            return LiteralsNode(values=[b"true", b"false"])
        if t == "null":
            return LiteralsNode(values=[b"null"])
        if t == "object":
            props_raw = s.get("properties") or {}
            required = [r for r in (s.get("required") or []) if r in props_raw]
            missing = [r for r in (s.get("required") or []) if r not in props_raw]
            props: list[tuple[str, Node]] = [(k, self.compile(v)) for k, v in props_raw.items()]
            ap = s.get("additionalProperties", True)
            for r in missing:
                # required key with no declared schema: generate per additionalProperties
                sub = ap if isinstance(ap, dict) else {}
                props.append((r, self.compile(sub)))
                required.append(r)
            return ObjectNode(props=props, required=frozenset(required))
        if t == "array":
            items = s.get("items", {})
            if isinstance(items, list):
                raise UnsupportedSchemaError("tuple-form items not supported")
            mx = s.get("maxItems")
            return ArrayNode(items=self.compile(items), min_items=int(s.get("minItems", 0)), max_items=None if mx is None else int(mx))
        raise UnsupportedSchemaError(f"unknown type: {t!r}")

    def any_scalar(self) -> Node:
        mx = self.max_string_chars
        return make_union([StringNode(max_len=mx), NumberNode(), LiteralsNode(values=[b"true", b"false", b"null"])])


def make_union(options: list[Node]) -> Node:
    """Resolve alternatives by their first byte, merging simple overlaps."""
    flat: list[Node] = []
    for o in options:
        flat.extend(o.options if isinstance(o, UnionNode) else [o])
    if len(flat) == 1:
        return flat[0]
    by_first: dict[int, list[Node]] = {}
    for o in flat:
        if isinstance(o, LiteralsNode):
            groups: dict[int, list[bytes]] = {}
            for v in o.values:
                groups.setdefault(v[0], []).append(v)
            for b, vals in groups.items():
                by_first.setdefault(b, []).append(LiteralsNode(values=vals))
        else:
            for b in o.first_bytes():
                by_first.setdefault(b, []).append(o)
    resolved: dict[int, Node] = {}
    memo: dict[tuple[int, ...], Node] = {}
    for b, cands in by_first.items():
        key = tuple(sorted(c.id for c in cands))
        if key not in memo:
            memo[key] = _merge(cands)
        resolved[b] = memo[key]
    targets = {n.id: n for n in resolved.values()}
    if len(targets) == 1:
        only = next(iter(targets.values()))
        if set(resolved) == set(only.first_bytes()):
            return only
    return UnionNode(by_first=resolved, options=flat)


def _merge(cands: list[Node]) -> Node:
    uniq = list({c.id: c for c in cands}.values())
    if len(uniq) == 1:
        return uniq[0]
    kinds = {c.kind for c in uniq}
    if kinds <= {"number", "literals"} and "number" in kinds:
        return NumberNode(integer=all(isinstance(c, NumberNode) and c.integer for c in uniq))
    if kinds == {"literals"}:
        return LiteralsNode(values=list(dict.fromkeys(v for c in uniq for v in c.values)))
    if kinds <= {"string", "literals"}:
        strs = [c for c in uniq if isinstance(c, StringNode)]
        return StringNode(min_len=min(c.min_len for c in strs), max_len=None if any(c.max_len is None for c in strs) else max(c.max_len for c in strs))
    raise UnsupportedSchemaError(f"ambiguous anyOf/oneOf alternatives: {sorted(kinds)}")


def compile_schema(schema: Any, max_string_chars: int | None = 300) -> Node:
    """Compile a JSON Schema (dict) into the decoder's node graph."""
    return _Compiler(schema if isinstance(schema, dict) else {}, max_string_chars).compile(schema)


def check_supported(schema: Any) -> tuple[bool, str]:
    try:
        compile_schema(schema)
        return True, ""
    except (UnsupportedSchemaError, RecursionError, KeyError, TypeError, ValueError) as e:
        return False, str(e)


# ---- sub-schema extraction for the field-wise strategy --------------------------------
@dataclass
class FieldSpec:
    path: str  # display path, e.g. "invoice.line_items[]"
    keys: tuple[str, ...]  # location in the assembled object
    schema: dict  # dereferenced sub-schema of this field
    required: bool
    kind: str  # "scalar" | "scalar_list" | "object_list"


def deref_all(schema: dict, root: dict | None = None, stack: tuple = ()) -> Any:
    """Inline every non-recursive $ref and merge allOf (used for card resolution & fieldwise)."""
    root = root if root is not None else schema
    comp = _Compiler(root, None)
    if isinstance(schema, list):
        return [deref_all(s, root, stack) for s in schema]
    if not isinstance(schema, dict):
        return schema
    s = schema
    if "$ref" in s:
        ref = s["$ref"]
        if ref in stack:
            raise UnsupportedSchemaError(f"recursive schema via {ref}")
        return deref_all(comp.deref(s), root, stack + (ref,))
    if "allOf" in s:
        s = comp.merge_allof(s)
    out = {}
    for k, v in s.items():
        if k in ("properties", "$defs", "definitions", "patternProperties"):
            if k in ("$defs", "definitions"):
                continue
            out[k] = {pk: deref_all(pv, root, stack) for pk, pv in v.items()}
        elif k in ("items", "additionalProperties") and isinstance(v, dict):
            out[k] = deref_all(v, root, stack)
        elif k in ("anyOf", "oneOf") and isinstance(v, list):
            out[k] = [deref_all(x, root, stack) for x in v]
        else:
            out[k] = copy.deepcopy(v)
    return out


def _types(s: dict) -> set[str]:
    t = s.get("type")
    if isinstance(t, list):
        return set(t)
    if t:
        return {t}
    if "properties" in s:
        return {"object"}
    if "items" in s:
        return {"array"}
    if "enum" in s or "const" in s:
        return {"enum"}
    for kw in ("anyOf", "oneOf"):
        if kw in s:
            out = set()
            for o in s[kw]:
                if isinstance(o, dict):
                    out |= _types(o)
            return out
    return {"any"}


def field_specs(schema: dict, root_name: str = "") -> list[FieldSpec]:
    """Walk the schema in declared key order and list the leaf fields to decode one by one."""
    s = deref_all(schema)
    specs: list[FieldSpec] = []

    def walk(node: dict, keys: tuple[str, ...], path: str, required: bool):
        t = _types(node) - {"null"}
        if t == {"object"} and node.get("properties"):
            req = set(node.get("required") or [])
            for k, v in node["properties"].items():
                walk(v, keys + (k,), f"{path}.{k}" if path else k, k in req)
            return
        if t == {"array"}:
            items = node.get("items") or {}
            it = _types(items) - {"null"} if isinstance(items, dict) else {"any"}
            kind = "object_list" if it == {"object"} else "scalar_list"
            specs.append(FieldSpec(path=path + "[]", keys=keys, schema=node, required=required, kind=kind))
            return
        specs.append(FieldSpec(path=path, keys=keys, schema=node, required=required, kind="scalar"))

    walk(s, (), root_name, True)
    return specs
