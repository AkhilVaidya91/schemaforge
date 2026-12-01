"""single: one prompt (system + schema + field guide + document), whole object decoded at once."""
from __future__ import annotations

import json
import re

from ..constrain.schema_ir import compile_schema
from ..engine import Engine, Metrics
from ..prompts.render import PromptOptions, single_pass_prompt
from ..prompts.resolve import ResolvedField

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_free_json(text: str):
    """Best-effort JSON parse of unconstrained output (code fences, leading prose)."""
    cands = [text.strip()]
    m = _FENCE.search(text)
    if m:
        cands.insert(0, m.group(1).strip())
    i, j = text.find("{"), text.rfind("}")
    if 0 <= i < j:
        cands.append(text[i : j + 1])
    for c in cands:
        try:
            return json.loads(c), True
        except Exception:
            continue
    return None, False


def run_single(engine: Engine, schema: dict, document: str, fields: list[ResolvedField], popts: PromptOptions,
               constrained: bool = True, max_new_tokens: int = 768, m: Metrics | None = None, root=None):
    m = m or Metrics()
    prefix, rest = single_pass_prompt(engine.tok, schema, document, fields, popts)
    ids_p = engine.tok.encode(prefix, add_special_tokens=False)
    ids_r = engine.tok.encode(rest, add_special_tokens=False)
    cache, h = engine.prefill_with_prefix(ids_p + ids_r, len(ids_p), m)
    if constrained:
        root = root or compile_schema(schema)
        out = engine.generate_constrained(cache, h, root, max_new_tokens, m)
        text = out.decode("utf-8", errors="replace")
        try:
            data, parsed = json.loads(text), True
        except Exception:
            data, parsed = None, False
    else:
        text = engine.generate_free(cache, h, max_new_tokens, m)
        data, parsed = parse_free_json(text)
    engine.finish(m, cache)
    return data, text, parsed, m, []
