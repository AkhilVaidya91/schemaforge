"""Benchmark data: hand-written examples/, paraloq/json_data_extraction, JSONSchemaBench subset."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..constrain.schema_ir import check_supported


@dataclass
class Item:
    id: str
    dataset: str
    schema_name: str
    schema: dict
    document: str | None
    gold: Any | None


def find_examples_dir(path: str | None = None) -> Path:
    cands = [Path(path)] if path else []
    cands += [Path.cwd() / "examples", Path(__file__).resolve().parents[3] / "examples"]
    for c in cands:
        if c.is_dir() and any(c.glob("*.schema.json")):
            return c
    raise FileNotFoundError("examples/ directory not found (pass --examples)")


def load_examples(path: str | None = None, per_schema: int | None = None) -> list[Item]:
    d = find_examples_dir(path)
    items = []
    for sp in sorted(d.glob("*.schema.json")):
        name = sp.name[: -len(".schema.json")]
        schema = json.loads(sp.read_text(encoding="utf-8"))
        docs = sorted((d / name).glob("*.txt"))
        if per_schema:
            docs = docs[:per_schema]
        for dp in docs:
            gp = dp.with_suffix(".json")
            gold = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else None
            items.append(Item(id=f"{name}/{dp.stem}", dataset="examples", schema_name=name, schema=schema,
                              document=dp.read_text(encoding="utf-8"), gold=gold))
    return items


def load_paraloq(n: int = 10, max_chars: int = 1500, seed: int = 0) -> tuple[list[Item], dict]:
    """Rows whose schema the decoder supports and whose text is short enough for a 0.8B model on CPU."""
    from datasets import load_dataset

    ds = load_dataset("paraloq/json_data_extraction", split="train")
    stats = {"rows": len(ds), "supported": 0, "short_and_supported": 0}
    pool = []
    for r in ds:
        try:
            schema = json.loads(r["schema"])
            gold = json.loads(r["item"])
        except Exception:
            continue
        ok, _ = check_supported(schema)
        if not ok:
            continue
        stats["supported"] += 1
        if len(r["text"]) <= max_chars and len(r["schema"]) <= 3000:
            stats["short_and_supported"] += 1
            pool.append(Item(id=f"paraloq/{r['item_id']}/{r['__index_level_0__']}", dataset="paraloq", schema_name=r["item_id"],
                             schema=schema, document=r["text"], gold=gold))
    random.Random(seed).shuffle(pool)
    return pool[:n], stats


JSB_CONFIGS = ["Github_easy", "Github_medium", "Glaiveai2K", "Kubernetes", "Snowplow", "JsonSchemaStore", "WashingtonPost", "Github_hard"]


def jsb_support_rates(configs=JSB_CONFIGS) -> dict:
    from datasets import load_dataset

    out = {}
    for cfg in configs:
        try:
            ds = load_dataset("epfl-dlab/JSONSchemaBench", cfg, split="test")
        except Exception as e:  # pragma: no cover
            out[cfg] = {"error": str(e)[:200]}
            continue
        n = sup = 0
        reasons: dict[str, int] = {}
        for r in ds:
            n += 1
            try:
                ok, why = check_supported(json.loads(r["json_schema"]))
            except Exception as e:
                ok, why = False, type(e).__name__
            sup += ok
            if not ok:
                key = why.split(":")[0][:60]
                reasons[key] = reasons.get(key, 0) + 1
        out[cfg] = {"schemas": n, "supported": sup, "rate": sup / n if n else None,
                    "top_unsupported": sorted(reasons.items(), key=lambda x: -x[1])[:4]}
    return out


def load_jsb(n: int = 24, configs=("Github_easy", "Glaiveai2K", "Github_medium", "Snowplow"), max_chars: int = 1200, seed: int = 0) -> list[Item]:
    """Supported, reasonably short schemas, sampled evenly across configs (compliance only, no gold)."""
    from datasets import load_dataset

    per = max(1, n // len(configs))
    items = []
    for cfg in configs:
        ds = load_dataset("epfl-dlab/JSONSchemaBench", cfg, split="test")
        pool = []
        for r in ds:
            if len(r["json_schema"]) > max_chars:
                continue
            try:
                s = json.loads(r["json_schema"])
            except Exception:
                continue
            if not isinstance(s, dict) or not check_supported(s)[0]:
                continue
            pool.append(Item(id=f"jsb/{cfg}/{r['unique_id']}", dataset="jsb", schema_name=cfg, schema=s, document=None, gold=None))
        random.Random(seed).shuffle(pool)
        items += pool[:per]
    return items[:n]
