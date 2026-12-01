"""Field-level precision / recall / F1 (by type), compliance and speed aggregation."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ..validate import normalize

_DT_SECONDS = re.compile(r"^(\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}):00(\.0+)?(z|[+-]\d{2}:?\d{2})?$")
_URL_SCHEME = re.compile(r"^https?://(www\.)?")


def norm_value(v: Any):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    if isinstance(v, str):
        s = normalize(v)
        m = _DT_SECONDS.match(s)
        if m:
            s = m.group(1).replace(" ", "t")
        s = _URL_SCHEME.sub("", s).rstrip("/")
        return s
    return normalize(str(v))


def values_match(p, g) -> bool:
    if isinstance(g, bool) or isinstance(p, bool):
        return p is g
    if isinstance(g, (int, float)) and isinstance(p, (int, float)):
        return math.isclose(float(p), float(g), rel_tol=1e-3, abs_tol=0.011)
    return norm_value(p) == norm_value(g)


def flatten(obj: Any, prefix: str = "") -> dict[str, tuple[str, Any]]:
    """path -> ("scalar", value) or ("multi", [values]) (lists of scalars / item fields of object lists)."""
    out: dict[str, tuple[str, Any]] = {}

    def walk(v, path, in_list):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, f"{path}.{k}" if path else k, in_list)
        elif isinstance(v, list):
            for x in v:
                walk(x, path + "[]", True)
            if not v and not in_list:
                out.setdefault(path + "[]", ("multi", []))
        elif v is None:
            return
        elif in_list:
            kind, vals = out.get(path, ("multi", []))
            vals.append(v)
            out[path] = ("multi", vals)
        else:
            out[path] = ("scalar", v)

    walk(obj, prefix, False)
    return out


def score(pred: Any, gold: Any) -> dict[str, dict]:
    """Per leaf path: {"tp","fp","fn"}."""
    P = flatten(pred if isinstance(pred, (dict, list)) else {})
    G = flatten(gold)
    res: dict[str, dict] = {}
    for path in set(P) | set(G):
        tp = fp = fn = 0
        pk, pv = P.get(path, (None, None))
        gk, gv = G.get(path, (None, None))
        if pk == "multi" or gk == "multi":
            pl = pv if isinstance(pv, list) else ([] if pv is None else [pv])
            gl = gv if isinstance(gv, list) else ([] if gv is None else [gv])
            pc, gc = Counter(map(norm_value, pl)), Counter(map(norm_value, gl))
            tp = sum((pc & gc).values())
            fp = sum(pc.values()) - tp
            fn = sum(gc.values()) - tp
        else:
            if pv is not None and gv is not None:
                if values_match(pv, gv):
                    tp = 1
                else:
                    fp = fn = 1
            elif pv is not None:
                fp = 1
            elif gv is not None:
                fn = 1
        res[path] = {"tp": tp, "fp": fp, "fn": fn}
    return res


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def _type_of(path: str, types: dict[str, str]) -> str:
    if path in types:
        return types[path]
    if path.endswith("[]") and path[:-2] in types:
        return types[path[:-2]]
    return "other"


def aggregate_fields(records: list[dict]) -> dict:
    """records carry "scores" (path -> counts) and "types" (path -> card type)."""
    tot = Counter()
    by_type: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        for path, c in (r.get("scores") or {}).items():
            t = _type_of(path, r.get("types") or {})
            for k in ("tp", "fp", "fn"):
                tot[k] += c[k]
                by_type[t][k] += c[k]
    return {"overall": prf(tot["tp"], tot["fp"], tot["fn"]),
            "by_type": {t: prf(c["tp"], c["fp"], c["fn"]) for t, c in sorted(by_type.items())}}


def pct(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


def aggregate_speed(records: list[dict]) -> dict:
    ms = [r["metrics"] for r in records if r.get("metrics")]
    if not ms:
        return {}
    s = lambda k: sum((m.get(k) or 0) for m in ms)  # noqa: E731
    out_tok = s("out_tokens")
    dec_t = s("decode_time") + s("forced_time")
    gen = s("gen_tokens")
    dense = s("dense_steps")
    steps = s("sparse_steps") + dense
    return {
        "n": len(ms),
        "latency_p50_s": pct([m.get("total_time") for m in ms], 50),
        "latency_p95_s": pct([m.get("total_time") for m in ms], 95),
        "latency_mean_s": float(np.mean([m.get("total_time") or 0 for m in ms])),
        "ttft_p50_s": pct([m.get("ttft") for m in ms], 50),
        "prefill_tok_s": s("prefill_tokens") / s("prefill_time") if s("prefill_time") else None,
        "decode_tok_s": out_tok / dec_t if dec_t else None,  # output tokens / decode-phase time
        "decode_step_ms": 1000 * s("decode_time") / s("decode_forwards") if s("decode_forwards") else None,
        "prefill_tokens_mean": s("prefill_tokens") / len(ms),
        "prefix_hit_tokens_mean": s("prefix_hit_tokens") / len(ms),
        "out_tokens_mean": out_tok / len(ms),
        "forward_passes_mean": s("forward_passes") / len(ms),
        "decode_forwards_mean": s("decode_forwards") / len(ms),
        "forced_share": s("forced_tokens") / out_tok if out_tok else None,
        "mask_ms_per_token": 1000 * s("mask_time") / gen if gen else None,
        "head_ms_per_step": 1000 * s("head_time") / steps if steps else None,
        "argmax_first_hit_rate": s("argmax_first_hits") / s("argmax_first_tries") if s("argmax_first_tries") else None,
        "mask_cache_hit_rate": s("mask_cache_hits") / s("mask_lookups") if s("mask_lookups") else None,
        "sparse_step_share": s("sparse_steps") / steps if steps else None,
        "budget_cutoffs": s("budget_cutoffs"),
        "snapshot_copies_mean": s("snapshot_copies") / len(ms),
        "snapshot_ms_per_copy": 1000 * s("snapshot_time") / s("snapshot_copies") if s("snapshot_copies") else None,
        "snapshot_mb": max((m.get("snapshot_bytes") or 0) for m in ms) / 2**20,
        "cache_mb_max": max((m.get("cache_bytes") or 0) for m in ms) / 2**20,
        "peak_rss_mb": max((m.get("peak_rss_mb") or 0) for m in ms),
    }


def aggregate(records: list[dict]) -> dict:
    n = len(records)
    out = {
        "n": n,
        "parse_rate": sum(bool(r.get("parsed")) for r in records) / n if n else None,
        "compliance_rate": sum(bool(r.get("compliant")) for r in records) / n if n else None,
        "full_valid_rate": sum(bool(r.get("fully_valid")) for r in records) / n if n else None,
        "errors": sum(1 for r in records if r.get("error")),
    }
    g = [r.get("grounding") for r in records if r.get("grounding") is not None]
    out["grounding_rate"] = float(np.mean(g)) if g else None
    if any(r.get("scores") for r in records):
        out["fields"] = aggregate_fields(records)
    out["speed"] = aggregate_speed(records)
    return out
