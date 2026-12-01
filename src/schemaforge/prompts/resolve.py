"""Choose a prompt card for every schema node.

Order (first match wins for the type card; then fields are merged):
  1. the schema node itself: description / examples, x-prompt / x-examples / x-type
  2. library card for x-type
  3. library card for format (date, email, uri, ...)
  4. card guessed from the field name (*_date, *email*, price|amount|total, is_*|has_*, ...)
  5. card for the plain JSON type (string, number, ...)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..constrain.schema_ir import FieldSpec, _types, deref_all, field_specs
from .cards import Example, PromptCard, TypeLibrary, default_library

FORMAT_TYPES = {
    "date": "date",
    "date-time": "date-time",
    "datetime": "date-time",
    "email": "email",
    "idn-email": "email",
    "uri": "uri",
    "url": "uri",
    "iri": "uri",
    "uri-reference": "uri",
    "phone": "phone",
}

# (pattern on the key, JSON types it applies to, library type)
NAME_RULES: list[tuple[re.Pattern, set, str]] = [
    (re.compile(r"(^|_)(is|has|can|was|should|allow)_|(^|_)(paid|enabled|active|remote|smoker|available|in_stock|open_access)$"), {"boolean"}, "boolean"),
    (re.compile(r"datetime|timestamp|_at$|_time$"), {"string"}, "date-time"),
    (re.compile(r"(^|_)(date|dob|birthday)($|_)|_date$|_on$|^date_of"), {"string"}, "date"),
    (re.compile(r"e_?mail"), {"string"}, "email"),
    (re.compile(r"(^|_)(url|uri|website|link|homepage)($|_)"), {"string"}, "uri"),
    (re.compile(r"phone|(^|_)tel($|_)|mobile|fax"), {"string"}, "phone"),
    (re.compile(r"address|street"), {"string"}, "address"),
    (re.compile(r"percent|pct|_rate$|^rate$|discount"), {"number", "integer"}, "percentage"),
    (re.compile(r"price|amount|total|cost|fee|salary|subtotal|tax$|balance|revenue|payment"), {"number", "integer"}, "money"),
    (re.compile(r"count|quantity|qty|(^|_)num_|number_of|(^|_)n_|_days$|_years$|pages$|years_"), {"integer", "number"}, "integer-count"),
    (re.compile(r"(^|_)(author|customer|patient|clinician|doctor|physician|contact_name|person|first_name|last_name|full_name|manager|recruiter)($|_|s$)"), {"string"}, "person-name"),
    (re.compile(r"(^|_)(id|sku|code|doi|isbn|zip|postcode|postal_code|serial|reference|ref)($|_)|_number$|_no$"), {"string"}, "id-code"),
]

DEFAULT_TYPES = {
    "string": "string",
    "number": "number",
    "integer": "integer",
    "boolean": "boolean",
    "array": "string-list",
}

NULL_POLICY = "If the document does not state it, answer null."


@dataclass
class ResolvedField:
    spec: FieldSpec
    card: PromptCard
    item_cards: list[PromptCard] | None = None  # for lists of objects


def humanize(key: str) -> str:
    key = re.sub(r"([a-z])([A-Z])", r"\1 \2", key)
    return key.replace("_", " ").replace("-", " ").strip().lower() or "value"


def _json_type(node: dict) -> str:
    t = _types(node) - {"null"}
    if "enum" in t:
        return "enum"
    for cand in ("object", "array", "string", "integer", "number", "boolean"):
        if cand in t:
            return cand
    return "string"


def _choose_type(key: str, node: dict, lib: TypeLibrary) -> tuple[str, str]:
    """Returns (library type name, source tag)."""
    xt = node.get("x-type")
    if xt and xt in lib:
        return xt, f"x-type:{xt}"
    if "enum" in node or "const" in node:
        return "enum", "enum"
    for kw in ("anyOf", "oneOf"):
        for o in node.get(kw) or []:
            if isinstance(o, dict) and "enum" in o:
                return "enum", "enum"
    fmt = node.get("format")
    if fmt in FORMAT_TYPES and FORMAT_TYPES[fmt] in lib:
        return FORMAT_TYPES[fmt], f"format:{fmt}"
    jt = _json_type(node)
    k = key.lower()
    for pat, types, tname in NAME_RULES:
        if jt in types and pat.search(k) and tname in lib:
            return tname, f"name:{tname}"
    return DEFAULT_TYPES.get(jt, "string"), f"type-default:{jt}"


def _enum_values(node: dict) -> list:
    if "enum" in node:
        return list(node["enum"])
    if "const" in node:
        return [node["const"]]
    vals = []
    for kw in ("anyOf", "oneOf"):
        for o in node.get(kw) or []:
            if isinstance(o, dict):
                vals += o.get("enum", [])
    return [v for v in vals if v is not None]


def make_card(path: str, key: str, node: dict, lib: TypeLibrary | None = None, nullable: bool = False) -> PromptCard:
    lib = lib or default_library()
    is_list = _json_type(node) == "array"
    item = node.get("items") if is_list and isinstance(node.get("items"), dict) else None
    tname, tsource = _choose_type(key, node, lib)
    entry = lib.get(tname)
    label = humanize(key)
    sources = []
    instruction = node.get("x-prompt") or node.get("description")
    if instruction:
        sources.append("schema")
        instruction = instruction.rstrip(". ")
    else:
        instruction = (entry.instruction if entry else "The {label}").format(label=label)
    hint = entry.hint if entry else ""
    enum_notes = None
    examples: list[Example] = []
    for ex in node.get("x-examples") or []:
        if isinstance(ex, dict):
            examples.append(Example(source=ex.get("source"), value=ex.get("value")))
        else:
            examples.append(Example(source=ex[0], value=ex[1]))
    for v in node.get("examples") or []:
        examples.append(Example(source=None, value=v))
    if node.get("x-examples") or node.get("examples"):
        if "schema" not in sources:
            sources.append("schema")
    if tname == "enum":
        vals = _enum_values(node)
        notes = node.get("x-enum-notes") or {}
        enum_notes = {str(v) if not isinstance(v, str) else v: notes.get(str(v), "") for v in vals}
        hint = "exactly one of: " + ", ".join(str(v) for v in vals)
    elif entry:
        examples += entry.examples
    if item is not None:
        # list of scalars: describe what each item looks like
        itname, _ = _choose_type(key.rstrip("s"), item, lib)
        if itname not in ("string", "string-list") and lib.get(itname):
            hint = f"{hint}; each item: {lib.get(itname).hint}"
        if "enum" in item:
            hint = f"{hint}; each item one of: " + ", ".join(str(v) for v in item["enum"])
    src = "+".join(sources + [tsource]) if sources else tsource
    return PromptCard(
        path=path,
        instruction=instruction,
        type_hint=hint,
        examples=examples,
        null_policy=NULL_POLICY if nullable else "",
        enum_notes=enum_notes,
        type_name=tname,
        source=src,
    )


def resolve_fields(schema: dict, lib: TypeLibrary | None = None) -> list[ResolvedField]:
    """One card per leaf field (field-wise units); lists of objects get one card per item field."""
    lib = lib or default_library()
    out = []
    for spec in field_specs(schema):
        key = spec.keys[-1] if spec.keys else "value"
        nullable = not spec.required
        if spec.kind == "object_list":
            items = spec.schema.get("items") or {}
            item_cards = []
            req = set(items.get("required") or [])
            for k, v in (items.get("properties") or {}).items():
                item_cards.append(make_card(f"{spec.path}.{k}", k, v, lib, nullable=k not in req))
            card = make_card(spec.path, key, spec.schema, lib, nullable=nullable)
            card.type_name = "object-list"
            card.type_hint = "a JSON list of objects, one per item in the document"
            card.examples = [e for e in card.examples if e.source is None]
            card.source = card.source.replace("type-default:array", "type-default:object-list")
            out.append(ResolvedField(spec=spec, card=card, item_cards=item_cards))
        else:
            out.append(ResolvedField(spec=spec, card=make_card(spec.path, key, spec.schema, lib, nullable=nullable)))
    return out


def leaf_types(schema: dict, lib: TypeLibrary | None = None) -> dict[str, str]:
    """Flattened leaf path -> library type name (used for the by-type metric breakdown)."""
    out = {}
    for rf in resolve_fields(schema, lib):
        if rf.item_cards:
            for c in rf.item_cards:
                out[c.path] = c.type_name
        else:
            out[rf.card.path] = rf.card.type_name
    return out


def lint_library(lib: TypeLibrary | None = None) -> list[str]:
    """Every example value must validate against its type's value schema."""
    import jsonschema

    lib = lib or default_library()
    problems = []
    for name in lib.names():
        t = lib.get(name)
        if not t.examples:
            problems.append(f"{name}: no examples")
        if not t.hint:
            problems.append(f"{name}: no hint")
        for ex in t.examples:
            try:
                jsonschema.validate(ex.value, t.schema or {})
            except jsonschema.ValidationError as e:
                problems.append(f"{name}: example {ex.value!r} fails its schema: {e.message}")
    return problems


def lint_schema_cards(schema: dict) -> list[str]:
    """x-examples / examples inside a user schema must validate against their own node."""
    import jsonschema

    problems = []
    s = deref_all(schema)
    for spec in field_specs(s):
        node = spec.schema
        for ex in node.get("x-examples") or []:
            v = ex.get("value") if isinstance(ex, dict) else ex[1]
            try:
                jsonschema.validate(v, node)
            except jsonschema.ValidationError as e:
                problems.append(f"{spec.path}: x-example {v!r} invalid: {e.message}")
    return problems
