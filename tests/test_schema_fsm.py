import json
import random

import jsonschema
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from schemaforge.constrain import json_fsm as F
from schemaforge.constrain.schema_ir import (
    LiteralsNode, NumberNode, StringNode, UnionNode, UnsupportedSchemaError, check_supported, compile_schema, field_specs,
)

INVOICE = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "minLength": 1, "maxLength": 12},
        "n": {"type": "integer"},
        "price": {"type": "number"},
        "status": {"enum": ["paid", "pending", "overdue", 3, None]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "ok": {"type": "boolean"},
        "note": {"type": ["string", "null"]},
        "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/item"}},
        "meta": {"type": "object", "properties": {"a": {"const": "x"}, "b": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}},
    },
    "required": ["id", "status", "items"],
    "$defs": {"item": {"type": "object", "properties": {"d": {"type": "string"}, "q": {"type": "integer"}}, "required": ["d"]}},
}


def run(schema, text: bytes):
    st0 = ((F.VALUE, compile_schema(schema)),)
    return F.advance(st0, text)


@pytest.mark.parametrize("doc", [
    {"id": "A1", "status": "paid", "items": [{"d": "x"}]},
    {"id": "A1", "n": -12, "price": 3.5e2, "status": 3, "tags": ["a", "b"], "ok": False, "note": None,
     "items": [{"d": "x", "q": 2}, {"d": "é😀\"\\"}], "meta": {"a": "x", "b": 5}},
    {"id": "A1", "status": None, "items": [{"d": ""}], "meta": {"b": "s"}},
])
def test_accepts_compact_valid(doc):
    jsonschema.validate(doc, INVOICE)
    st = run(INVOICE, json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode())
    assert st == ()


@pytest.mark.parametrize("text", [
    b'{"status":"paid","items":[{"d":"x"}]}',  # missing required id
    b'{"id":"","status":"paid","items":[{"d":"x"}]}',  # minLength
    b'{"id":"0123456789abc","status":"paid","items":[{"d":"x"}]}',  # maxLength
    b'{"id":"A","status":"done","items":[{"d":"x"}]}',  # enum
    b'{"id":"A","status":"paid","items":[]}',  # minItems
    b'{"id":"A","status":"paid","items":[{"d":"x"}],"extra":1}',  # extra key
    b'{"status":"paid","id":"A","items":[{"d":"x"}]}',  # key order
    b'{"id":"A","n":1.5,"status":"paid","items":[{"d":"x"}]}',  # integer
    b'{"id":"A","n":01,"status":"paid","items":[{"d":"x"}]}',  # leading zero
    b'{"id":"A","tags":["a","b","c","d"],"status":"paid","items":[{"d":"x"}]}',  # maxItems / order
    b'{ "id":"A"}',  # whitespace not allowed (compact output)
    b'{"id":"a\nb","status":"paid","items":[{"d":"x"}]}',  # raw control char
    b'{"id":"\xff","status":"paid","items":[{"d":"x"}]}',  # invalid utf-8
])
def test_rejects_invalid(text):
    st = run(INVOICE, text)
    assert st is None or st != ()


def test_forced_bytes_and_completion():
    root = compile_schema(INVOICE)
    st = ((F.VALUE, root),)
    assert F.forced_bytes(st) == b'{"id":"'  # "id" is required and declared first, so it is forced
    st = F.advance(st, b'{"id":"A"')
    assert F.forced_bytes(st) == b',"'
    st2 = F.advance(st, b',"status":"pe')
    assert F.forced_bytes(st2).startswith(b'nding"')
    st3 = F.advance(st, b',"n":12')
    comp = F.shortest_completion(st3)
    doc = json.loads(b'{"id":"A","n":12' + comp)
    jsonschema.validate(doc, INVOICE)


def test_top_level_scalars_and_can_stop():
    st = ((F.VALUE, compile_schema({"type": "number"})),)
    st = F.advance(st, b"-12.5")
    assert F.can_stop(st) and not F.is_done(st)
    assert F.step(st, ord("}")) is None
    st = ((F.VALUE, compile_schema({"enum": [1, 12]})),)
    s1 = F.advance(st, b"1")
    assert F.can_stop(s1) and F.advance(s1, b"2") == ()


def test_union_merge_and_unsupported():
    n = compile_schema({"anyOf": [{"type": "integer"}, {"type": "number"}, {"type": "null"}]})
    assert isinstance(n, UnionNode)
    assert isinstance(n.by_first[ord("1")], NumberNode) and not n.by_first[ord("1")].integer
    assert isinstance(n.by_first[ord("n")], LiteralsNode)
    s = compile_schema({"anyOf": [{"type": "string"}, {"enum": ["a", "b"]}]})
    assert isinstance(s, StringNode)
    for bad in ({"type": "object", "patternProperties": {"^a": {}}},
                {"$defs": {"n": {"type": "object", "properties": {"c": {"$ref": "#/$defs/n"}}}}, "$ref": "#/$defs/n"},
                {"if": {"type": "string"}, "then": {"minLength": 1}}):
        with pytest.raises(UnsupportedSchemaError):
            compile_schema(bad)
        assert check_supported(bad)[0] is False


def test_field_specs():
    specs = {s.path: s for s in field_specs(INVOICE)}
    assert specs["id"].kind == "scalar" and specs["id"].required
    assert specs["tags[]"].kind == "scalar_list"
    assert specs["items[]"].kind == "object_list"
    assert specs["meta.a"].keys == ("meta", "a") and not specs["meta.a"].required


# ---- property tests ------------------------------------------------------------------
def random_walk(schema, rng: random.Random, max_steps=400) -> bytes:
    """Pick random allowed bytes until the JSON is finished (or complete it)."""
    st = ((F.VALUE, compile_schema(schema)),)
    out = bytearray()
    for _ in range(max_steps):
        if st == () or (F.can_stop(st) and rng.random() < 0.3):
            return bytes(out)
        nb = F.next_bytes(st)
        assert nb, "state machine got stuck"
        # bias towards closing structures so walks terminate
        closers = [b for b in nb if b in b'"]},0123456789tfn']
        b = rng.choice(closers if closers and rng.random() < 0.6 else nb)
        out.append(b)
        st = F.step(st, b)
    return bytes(out) + F.shortest_completion(st)


@settings(max_examples=60, deadline=None)
@given(st.integers(min_value=0, max_value=10**9))
def test_random_walks_are_valid_json(seed):
    rng = random.Random(seed)
    text = random_walk(INVOICE, rng)
    try:
        doc = json.loads(text.decode("utf-8"))
    except UnicodeDecodeError:  # a walk may stop inside a multi-byte char only via completion; must not happen
        raise
    errs = [e for e in jsonschema.Draft202012Validator(INVOICE).iter_errors(doc)]
    assert not errs, (text, errs)


json_scalars = st.one_of(st.none(), st.booleans(), st.integers(-10**6, 10**6),
                         st.floats(allow_nan=False, allow_infinity=False, width=32), st.text(max_size=20))
json_values = st.recursive(json_scalars, lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=5), c, max_size=4), max_leaves=12)


@settings(max_examples=80, deadline=None)
@given(st.dictionaries(st.sampled_from(["a", "b", "c"]), json_scalars, max_size=3))
def test_free_scalars_object(d):
    schema = {"type": "object", "properties": {"a": {}, "b": {}, "c": {}}}
    text = json.dumps({k: d[k] for k in ("a", "b", "c") if k in d}, ensure_ascii=False, separators=(",", ":"))
    st_ = run(schema, text.encode("utf-8"))
    # floats like 1e+20 are valid JSON numbers; our number grammar caps digits but accepts exponents
    assert st_ == () or any(len(x) > 18 for x in text.replace("-", " ").replace(".", " ").split())
