"""Cache tests against the real Qwen3.5-0.8B (DeltaNet + attention hybrid cache)."""
import json
from pathlib import Path

import jsonschema
import pytest
import torch

from schemaforge import cache as C

pytestmark = pytest.mark.model
EX = Path(__file__).resolve().parents[1] / "examples"
IDS = [9707, 11, 1092, 525, 498, 30, 21927, 2064, 315, 279, 1156, 13, 576, 4226, 374, 264]


@torch.inference_mode()
def test_full_prefill_equals_incremental_decode(engine):
    full = engine.lm.body(input_ids=torch.tensor([IDS]), cache=engine.new_cache()).last_hidden_state[0]
    c = engine.new_cache()
    hs = [engine.forward([t], c) for t in IDS]
    inc = torch.stack(hs)
    assert torch.allclose(full, inc, atol=2e-3, rtol=1e-3), (full - inc).abs().max()


@torch.inference_mode()
def test_multi_token_into_populated_cache(engine):
    """Guards the transformers #45513 path: chunked DeltaNet with an initial state."""
    a, b = IDS[:6], IDS[6:]
    c1 = engine.new_cache()
    engine.forward(a, c1)
    h_chunk = engine.forward(b, c1)  # several tokens into a populated cache
    c2 = engine.new_cache()
    engine.forward(a, c2)
    for t in b:
        h_step = engine.forward([t], c2)
    assert torch.allclose(h_chunk, h_step, atol=2e-3, rtol=1e-3), (h_chunk - h_step).abs().max()
    # and both equal processing everything at once
    h_full = engine.forward(IDS, engine.new_cache())
    assert torch.allclose(h_chunk, h_full, atol=2e-3, rtol=1e-3)


@torch.inference_mode()
def test_snapshot_restore_identical_continuations(engine):
    c = engine.new_cache()
    engine.forward(IDS, c)
    snap = C.snapshot(c)

    def greedy(cache, start, n=6):
        out, h = [], engine.forward([start], cache)
        for _ in range(n):
            t = int(torch.argmax(engine.head.dense(h)))
            out.append(t)
            h = engine.forward([t], cache)
        return out

    first = greedy(C.restore(snap), 13)
    _ = greedy(C.restore(snap), 4226)  # a different branch must not leak into the snapshot
    second = greedy(C.restore(snap), 13)
    assert first == second
    assert C.cache_nbytes(snap) > 0


def test_fieldwise_extract_validates(lm):
    from schemaforge.core import SchemaForge

    sf = SchemaForge(lm=lm)
    schema = json.loads((EX / "invoice.schema.json").read_text(encoding="utf-8"))
    doc = (EX / "invoice" / "001.txt").read_text(encoding="utf-8")
    r = sf.extract(doc, schema, strategy="fieldwise")
    assert r.parsed and r.compliant
    jsonschema.validate(r.data, schema)
    assert r.data["invoice_number"] == "INV-2024-0412"


def test_single_constrained_validates(lm):
    from schemaforge.core import SchemaForge

    sf = SchemaForge(lm=lm)
    schema = json.loads((EX / "job_posting.schema.json").read_text(encoding="utf-8"))
    doc = (EX / "job_posting" / "001.txt").read_text(encoding="utf-8")
    r = sf.extract(doc, schema, strategy="single", max_new_tokens=60)  # tight budget: completion must still validate
    assert r.parsed and r.compliant
    jsonschema.validate(r.data, schema)
