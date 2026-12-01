"""Micro-benchmarks: threads, dtype, int8, output layer (sparse vs dense), snapshot copy, masks."""
from __future__ import annotations

import gc
import json
import time

import torch

from .. import cache as C
from ..constrain import json_fsm as F
from ..constrain.masker import Masker
from ..constrain.schema_ir import compile_schema
from ..engine import Engine
from ..model import load_model


def _timeit(fn, n=5, warm=1):
    for _ in range(warm):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n


@torch.inference_mode()
def _prefill_decode(eng: Engine, prompt_len=256, decode_steps=12):
    ids = list(range(2000, 2000 + prompt_len))
    c = eng.new_cache()
    eng.forward(ids[:16], c)  # warm-up
    c = eng.new_cache()
    t = time.perf_counter()
    h = eng.forward(ids, c)
    tp = time.perf_counter() - t
    eng.forward([5], c)
    t = time.perf_counter()
    for i in range(decode_steps):
        h = eng.forward([100 + i], c)
        eng.head.dense(h)
    td = (time.perf_counter() - t) / decode_steps
    return {"prefill_tok_s": prompt_len / tp, "prefill_s": tp, "decode_step_ms": 1000 * td, "decode_tok_s": 1 / td}


def run_micro(log=print, threads: int | None = None) -> dict:
    res: dict = {}
    # ---- fp32 model: thread sweep, head, snapshot, masks ----
    lm = load_model(dtype="fp32", threads=threads)
    eng = Engine(lm)
    default_threads = torch.get_num_threads()
    res["default_threads"] = default_threads
    sweep = []
    import os

    max_t = os.cpu_count() or default_threads
    for t in sorted({1, 2, 4, default_threads, max_t} | ({6, 8} if max_t >= 8 else set())):
        if t > max_t:
            continue
        torch.set_num_threads(t)
        r = _prefill_decode(eng)
        r["threads"] = t
        sweep.append(r)
        log(f"[micro] threads={t} {json.dumps({k: round(v, 2) for k, v in r.items()})}")
    torch.set_num_threads(default_threads)
    res["threads"] = sweep

    # output layer: dense vs scoring only the allowed rows
    h = torch.randn(lm.head_weight.shape[1])
    head = {"dense_ms": 1000 * _timeit(lambda: eng.head.dense(h), n=20)}
    for k in (2, 16, 256, 4096, 32768):
        ids = torch.randint(0, eng.head.vocab_size, (k,))
        head[f"sparse_{k}_ms"] = 1000 * _timeit(lambda: eng.head.sparse(h, ids), n=20)
    res["head"] = head
    log(f"[micro] head {head}")

    # cache snapshot cost after a ~400-token document
    with torch.inference_mode():
        c = eng.new_cache()
        eng.forward(list(range(3000, 3400)), c)
    res["snapshot"] = {"doc_tokens": 400, "cache_mb": C.cache_nbytes(c) / 2**20,
                       "copy_ms": 1000 * _timeit(lambda: C.snapshot(c), n=10)}
    with torch.inference_mode():
        c2 = eng.new_cache()
        eng.forward(list(range(3000, 3100)), c2)
    res["snapshot_100"] = {"doc_tokens": 100, "cache_mb": C.cache_nbytes(c2) / 2**20,
                           "copy_ms": 1000 * _timeit(lambda: C.snapshot(c2), n=10)}
    log(f"[micro] snapshot {res['snapshot']}")

    # masks: cold computation per state class, cached lookup
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"},
              "s": {"enum": ["paid", "pending", "overdue"]}, "ok": {"type": "boolean"}}, "required": ["name", "n", "s", "ok"]}
    root = compile_schema(schema)
    st0 = ((F.VALUE, root),)
    states = {"structural (object start)": b"", "string body": b'{"name":"Ac', "number": b'{"name":"A","n":1',
              "enum value": b'{"name":"A","n":1,"s":"', "boolean": b'{"name":"A","n":1,"s":"paid","ok":'}
    masks = {}
    for label, prefix in states.items():
        st = F.advance(st0, prefix)
        m = Masker(eng.vocab, use_cache=False)
        t = time.perf_counter()
        e = m.allowed(st)
        cold = time.perf_counter() - t
        m2 = Masker(eng.vocab, use_cache=True)
        m2.allowed(st)
        warm = _timeit(lambda: m2.allowed(st), n=50, warm=0)
        nocls = Masker(eng.vocab, use_cache=False, use_classes=False)
        t = time.perf_counter()
        e2 = nocls.allowed(st)
        trie = time.perf_counter() - t
        masks[label] = {"allowed": e.size, "cold_ms": 1000 * cold, "cached_ms": 1000 * warm, "trie_only_ms": 1000 * trie,
                        "trie_only_allowed": e2.size}
    res["masks"] = masks
    log(f"[micro] masks {masks}")
    del eng, lm
    gc.collect()

    # ---- dtype: bf16 ----
    for label, kw in (("bf16", dict(dtype="bf16")), ("int8", dict(dtype="fp32", int8=True)), ("fp32", dict(dtype="fp32"))):
        lm = load_model(threads=threads, **kw)
        eng = Engine(lm)
        r = _prefill_decode(eng, prompt_len=128, decode_steps=8)
        r["weights_mb"] = sum(p.numel() * p.element_size() for p in lm.model.parameters()) / 2**20
        res.setdefault("dtype", {})[label] = r
        log(f"[micro] {label} {json.dumps({k: round(v, 2) for k, v in r.items()})}")
        del eng, lm
        gc.collect()
    return res
