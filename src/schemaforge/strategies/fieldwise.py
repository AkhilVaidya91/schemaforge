"""fieldwise: prefill the document once, snapshot S_doc, then decode one field at a time."""
from __future__ import annotations

import json
import time

from ..constrain.schema_ir import compile_schema
from ..engine import Engine, Metrics
from ..prompts.render import PromptOptions, fieldwise_prompts
from ..prompts.resolve import ResolvedField
from .assemble import assemble, nullable_schema

MAX_TOKENS = {"scalar": 48, "scalar_list": 96, "object_list": 384}


def run_fieldwise(engine: Engine, schema: dict, document: str, fields: list[ResolvedField], popts: PromptOptions,
                  m: Metrics | None = None, max_new_tokens: dict | None = None):
    m = m or Metrics()
    budget = {**MAX_TOKENS, **(max_new_tokens or {})}
    sys_text, doc_text, suffix, field_texts = fieldwise_prompts(engine.tok, document, fields, popts)
    enc = lambda s: engine.tok.encode(s, add_special_tokens=False)  # noqa: E731
    ids_sys, ids_doc = enc(sys_text), enc(doc_text)
    reuse = engine.opts.snapshot_reuse
    snap = None
    if reuse:
        cache, _ = engine.prefill_with_prefix(ids_sys + ids_doc, len(ids_sys), m)
        snap = engine.snapshot(cache, m)
        m.snapshot_bytes = max(m.snapshot_bytes, _nbytes(snap))
    values, per_field = [], []
    for rf, ftext in zip(fields, field_texts):
        t0 = time.perf_counter()
        if reuse:
            cache = engine.restore(snap, m)
        else:
            cache, _ = engine.prefill_with_prefix(ids_sys + ids_doc, len(ids_sys), m)
        ids_f = enc(ftext + suffix)
        h = engine.prefill(ids_f, cache, m)
        fschema = rf.spec.schema if rf.spec.required else nullable_schema(rf.spec.schema)
        root = compile_schema(fschema)
        out = engine.generate_constrained(cache, h, root, budget[rf.spec.kind], m)
        try:
            val = json.loads(out.decode("utf-8", errors="replace"))
        except Exception:
            val = None
        values.append((rf.spec.keys, val, rf.spec.schema, rf.spec.required))
        per_field.append({"path": rf.card.path, "type": rf.card.type_name, "source": rf.card.source,
                          "prompt_tokens": len(ids_f), "value": val, "ms": round(1000 * (time.perf_counter() - t0), 1)})
        engine.finish(m, cache)
    data = assemble(values)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    engine.finish(m)
    return data, text, True, m, per_field


def _nbytes(c):
    from ..cache import cache_nbytes

    return cache_nbytes(c)
