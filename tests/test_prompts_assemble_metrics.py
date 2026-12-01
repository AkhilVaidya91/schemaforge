import json
from pathlib import Path

import jsonschema
import pytest

from schemaforge.bench.metrics import aggregate_fields, flatten, prf, score
from schemaforge.constrain.schema_ir import deref_all
from schemaforge.prompts import PromptOptions, lint_library, register_type, resolve_fields
from schemaforge.prompts.cards import TypeLibrary, default_library
from schemaforge.prompts.render import build_guide, field_prompt_text
from schemaforge.prompts.resolve import make_card
from schemaforge.strategies.assemble import allows_null, assemble, nullable_schema
from schemaforge.validate import appears_in, normalize, validate

EX = Path(__file__).resolve().parents[1] / "examples"


def test_library_lint_clean():
    assert lint_library() == []
    assert len(default_library().names()) >= 15


@pytest.mark.parametrize("key,node,expected_type,source_prefix", [
    ("x", {"type": "string", "x-type": "phone"}, "phone", "x-type"),
    ("x", {"type": "string", "format": "date"}, "date", "format"),
    ("due_date", {"type": "string"}, "date", "name"),
    ("contact_email", {"type": "string"}, "email", "name"),
    ("total", {"type": "number"}, "money", "name"),
    ("is_active", {"type": "boolean"}, "boolean", "name"),
    ("status", {"enum": ["a", "b"]}, "enum", "enum"),
    ("misc", {"type": "number"}, "number", "type-default"),
    ("words", {"type": "array", "items": {"type": "string"}}, "string-list", "type-default"),
])
def test_card_choice(key, node, expected_type, source_prefix):
    c = make_card(key, key, node)
    assert c.type_name == expected_type
    assert c.source.split("+")[-1].startswith(source_prefix)


def test_schema_description_wins_and_merges():
    c = make_card("total", "total", {"type": "number", "description": "Grand total incl. tax",
                                     "x-examples": [{"source": "Sum: 5 USD", "value": 5}]})
    assert c.instruction == "Grand total incl. tax"
    assert c.source.startswith("schema+name:money")
    assert c.examples[0].value == 5 and len(c.examples) > 1  # schema example first, then library examples


def test_register_type():
    lib = TypeLibrary()
    lib.types = dict(default_library().types)
    lib.register("sku", hint="SKU code", examples=[("SKU: AB-1", "AB-1")])
    c = make_card("p", "p", {"type": "string", "x-type": "sku"}, lib)
    assert c.type_name == "sku" and c.examples[0].value == "AB-1"
    register_type("isbn", hint="ISBN-13 digits", examples=[{"source": "ISBN 978-0-00-000000-2", "value": "9780000000002"}])
    assert "isbn" in default_library()


def test_templates_and_budget():
    schema = json.loads((EX / "invoice.schema.json").read_text(encoding="utf-8"))
    fields = resolve_fields(deref_all(schema))
    t1 = field_prompt_text(fields[1], PromptOptions(k=3))
    assert "Format: ISO 8601" in t1 and t1.rstrip().endswith("Value:") and t1.count("->") == 3
    t0 = field_prompt_text(fields[1], PromptOptions(k=0))
    assert "->" not in t0
    tn = field_prompt_text(fields[1], PromptOptions(mode="none"))
    assert "Format" not in tn
    tiny = field_prompt_text(fields[1], PromptOptions(k=3, field_budget=60))
    assert tiny.count("->") < 3  # budget drops examples
    guide = build_guide(fields, PromptOptions(k=1))
    assert any("line_items[].unit_price" in g for g in guide)
    assert len(build_guide(fields, PromptOptions(k=1, guide_budget=50))) < len(guide)


def test_examples_gold_valid():
    n = 0
    for sp in EX.glob("*.schema.json"):
        s = json.loads(sp.read_text(encoding="utf-8"))
        for g in (EX / sp.name.replace(".schema.json", "")).glob("*.json"):
            jsonschema.validate(json.loads(g.read_text(encoding="utf-8")), s)
            n += 1
    assert n == 30


def test_assemble():
    s_str = {"type": "string"}
    out = assemble([(("a",), "x", s_str, True), (("b", "c"), 3, {"type": "integer"}, False),
                    (("d",), None, s_str, False), (("e",), None, {"type": ["string", "null"]}, False)])
    assert out == {"a": "x", "b": {"c": 3}, "e": None}
    assert allows_null(nullable_schema(s_str)) and nullable_schema({"type": "null"}) == {"type": "null"}


def test_metrics():
    gold = {"a": "Acme Corp", "n": 5, "tags": ["x", "y"], "items": [{"d": "p", "q": 1}, {"d": "r", "q": 2}], "t": "2024-01-01T10:00:00"}
    pred = {"a": "acme corp.", "n": 5.0, "tags": ["y", "z"], "items": [{"d": "p", "q": 2}], "t": "2024-01-01T10:00", "extra": True}
    sc = score(pred, gold)
    assert sc["a"]["tp"] == 1 and sc["n"]["tp"] == 1 and sc["t"]["tp"] == 1
    assert sc["tags[]"] == {"tp": 1, "fp": 1, "fn": 1}
    assert sc["items[].q"] == {"tp": 1, "fp": 0, "fn": 1}
    assert sc["extra"]["fp"] == 1
    agg = aggregate_fields([{"scores": sc, "types": {"a": "string", "tags[]": "string-list"}}])
    assert 0 < agg["overall"]["f1"] < 1 and "string" in agg["by_type"]
    assert prf(0, 0, 0)["f1"] == 0
    assert flatten({"x": []}) == {"x[]": ("multi", [])}


def test_validate_and_grounding():
    schema = {"type": "object", "properties": {"d": {"type": "string", "format": "date", "pattern": "^\\d{4}"}, "n": {"type": "integer", "maximum": 3}}}
    r = validate({"d": "May 1", "n": 5}, schema)
    assert r.compliant and not r.fully_valid and len(r.post_errors) >= 2
    r = validate({"d": 5}, schema)
    assert not r.compliant
    src = normalize("Bill to: Maria  Gonzalez, 12 Elm St.")
    assert appears_in("maria gonzalez", src) and appears_in("12 Elm Street", src, 0.8) and not appears_in("Peter Pan", src)
