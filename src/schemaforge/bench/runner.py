"""Benchmark suites: run configurations, write per-item JSONL (resumable), then summaries."""
from __future__ import annotations

import json
import platform
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ..constrain.schema_ir import compile_schema, deref_all
from ..core import SchemaForge, collect_strings
from ..engine import EngineOptions, Metrics
from ..prompts.render import PromptOptions, chat, single_pass_prompt
from ..prompts.resolve import leaf_types, resolve_fields
from ..strategies.single import parse_free_json
from ..validate import validate
from . import datasets as D
from .metrics import aggregate, score

ALL_OFF = dict(jump_forward=False, token_healing=False, sparse_head=False, argmax_first=False, mask_cache=False, snapshot_reuse=False, prefix_cache=False)


@dataclass
class RunConfig:
    name: str
    group: str  # report section
    dataset: str = "examples"  # examples | paraloq | jsb
    strategy: str = "fieldwise"  # fieldwise | single | hf
    constrained: bool = True
    mode: str = "cards"
    k: int = 1
    engine: dict = field(default_factory=dict)
    per_schema: int | None = None  # examples subset: first N docs of every schema
    limit: int | None = None
    int8: bool = False
    max_new_tokens: int = 768


def _cfg(name, group, **kw):
    return RunConfig(name=name, group=group, **kw)


SUITES: dict[str, list[RunConfig]] = {
    "smoke": [
        _cfg("ex_single", "main", strategy="single", per_schema=1),
        _cfg("ex_fieldwise", "main", strategy="fieldwise", per_schema=1),
        _cfg("ex_single_free", "decoding", strategy="single", constrained=False, per_schema=1),
        _cfg("jsb_constrained", "jsb", dataset="jsb", strategy="jsb", limit=4, max_new_tokens=192),
        _cfg("jsb_free", "jsb", dataset="jsb", strategy="jsb", constrained=False, limit=4, max_new_tokens=192),
    ],
    "full": [
        # accuracy + compliance on the hand-labelled set (30 docs)
        _cfg("ex_single", "main", strategy="single"),
        _cfg("ex_fieldwise", "main", strategy="fieldwise"),
        _cfg("ex_single_free", "decoding", strategy="single", constrained=False),
        _cfg("ex_hf_generate", "decoding", strategy="hf", constrained=False, per_schema=2),
        # prompt library: no cards / hints only (k=0) / hints + k-shot (15 docs; k=1 rows come from the main runs)
        _cfg("pl_fieldwise_none", "prompt", strategy="fieldwise", mode="none", k=0, per_schema=3),
        _cfg("pl_fieldwise_k0", "prompt", strategy="fieldwise", k=0, per_schema=3),
        _cfg("pl_fieldwise_k3", "prompt", strategy="fieldwise", k=3, per_schema=3),
        _cfg("pl_single_none", "prompt", strategy="single", mode="none", k=0, per_schema=3),
        _cfg("pl_single_k0", "prompt", strategy="single", k=0, per_schema=3),
        # speed ablations: each optimization off on its own
        _cfg("abl_fw_all_on", "ablation", strategy="fieldwise", per_schema=1),
        _cfg("abl_fw_no_jump_forward", "ablation", strategy="fieldwise", per_schema=1, engine=dict(jump_forward=False)),
        _cfg("abl_fw_no_token_healing", "ablation", strategy="fieldwise", per_schema=1, engine=dict(token_healing=False)),
        _cfg("abl_fw_no_sparse_head", "ablation", strategy="fieldwise", per_schema=1, engine=dict(sparse_head=False)),
        _cfg("abl_fw_no_argmax_first", "ablation", strategy="fieldwise", per_schema=1, engine=dict(argmax_first=False)),
        _cfg("abl_fw_no_mask_cache", "ablation", strategy="fieldwise", per_schema=1, engine=dict(mask_cache=False)),
        _cfg("abl_fw_no_snapshot_reuse", "ablation", strategy="fieldwise", per_schema=1, engine=dict(snapshot_reuse=False)),
        _cfg("abl_fw_all_off", "ablation", strategy="fieldwise", per_schema=1, engine=dict(ALL_OFF)),
        _cfg("abl_single_all_on", "ablation", strategy="single", per_schema=2),
        _cfg("abl_single_no_jump_forward", "ablation", strategy="single", per_schema=2, engine=dict(jump_forward=False)),
        _cfg("abl_single_no_token_healing", "ablation", strategy="single", per_schema=2, engine=dict(token_healing=False)),
        _cfg("abl_single_no_prefix_cache", "ablation", strategy="single", per_schema=2, engine=dict(prefix_cache=False)),
        _cfg("abl_single_all_off", "ablation", strategy="single", per_schema=2, engine=dict(ALL_OFF)),
        # int8 dynamic quantization: speed and accuracy
        _cfg("int8_fieldwise", "int8", strategy="fieldwise", per_schema=3, int8=True),
        _cfg("int8_single", "int8", strategy="single", per_schema=3, int8=True),
        # public data
        _cfg("pq_single", "paraloq", dataset="paraloq", strategy="single", limit=10, max_new_tokens=640),
        _cfg("pq_fieldwise", "paraloq", dataset="paraloq", strategy="fieldwise", limit=10),
        _cfg("pq_single_free", "paraloq", dataset="paraloq", strategy="single", constrained=False, limit=10, max_new_tokens=640),
        _cfg("jsb_constrained", "jsb", dataset="jsb", strategy="jsb", limit=24, max_new_tokens=256),
        _cfg("jsb_free", "jsb", dataset="jsb", strategy="jsb", constrained=False, limit=24, max_new_tokens=256),
    ],
}


# --------------------------------------------------------------------------------------
class Bench:
    def __init__(self, out_dir: str | Path, device: str = "pc", examples: str | None = None, threads: int | None = None, log=print):
        self.out = Path(out_dir)
        self.device = device
        self.raw = self.out / "raw" / device
        self.raw.mkdir(parents=True, exist_ok=True)
        self.examples_dir = examples
        self.threads = threads
        self.log = log
        self._sf: dict[bool, SchemaForge] = {}
        self._items: dict = {}

    def sf(self, int8: bool) -> SchemaForge:
        if int8 not in self._sf:
            # keep at most one model in memory
            for k in list(self._sf):
                del self._sf[k]
            sf = SchemaForge(int8=int8, threads=self.threads)
            with torch.inference_mode():  # warm-up
                c = sf.engine.new_cache()
                sf.engine.forward(list(range(1000, 1064)), c)
                sf.engine.forward([1000], c)
            self._sf[int8] = sf
        return self._sf[int8]

    def items(self, cfg: RunConfig) -> list[D.Item]:
        key = (cfg.dataset, cfg.per_schema, cfg.limit)
        if key not in self._items:
            if cfg.dataset == "examples":
                its = D.load_examples(self.examples_dir, per_schema=cfg.per_schema)
            elif cfg.dataset == "paraloq":
                its, stats = D.load_paraloq(n=cfg.limit or 10)
                (self.raw / "paraloq_stats.json").write_text(json.dumps(stats, indent=1))
            elif cfg.dataset == "jsb":
                its = D.load_jsb(n=cfg.limit or 24)
            else:
                raise ValueError(cfg.dataset)
            if cfg.limit and cfg.dataset == "examples":
                its = its[: cfg.limit]
            self._items[key] = its
        return self._items[key]

    # ---------------------------------------------------------------------------------
    def run_suite(self, suite: str, only: list[str] | None = None, micro: bool = True):
        cfgs = [c for c in SUITES[suite] if not only or c.name in only]
        meta = {"device": self.device, "suite": suite, "platform": platform.platform(), "machine": platform.machine(),
                "processor": platform.processor(), "torch": torch.__version__, "threads": torch.get_num_threads(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            import transformers

            meta["transformers"] = transformers.__version__
        except Exception:
            pass
        (self.raw / "meta.json").write_text(json.dumps(meta, indent=1))
        # int8 runs last so the fp32 model is loaded once
        cfgs.sort(key=lambda c: c.int8)
        for cfg in cfgs:
            self.run_config(cfg)
        if micro and suite == "full":
            from .micro import run_micro

            mp = self.raw / "micro.json"
            if not mp.exists():
                self._sf.clear()
                res = run_micro(self.log, threads=self.threads)
                mp.write_text(json.dumps(res, indent=1))
            sp = self.raw / "jsb_support.json"
            if not sp.exists():
                sp.write_text(json.dumps(D.jsb_support_rates(), indent=1))
        self.summarize(suite)

    def run_config(self, cfg: RunConfig):
        path = self.raw / f"{cfg.name}.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
        items = self.items(cfg)
        todo = [it for it in items if it.id not in done]
        if not todo:
            self.log(f"[{cfg.name}] done ({len(done)} items)")
            return
        sf = self.sf(cfg.int8)
        sf.engine.set_options(EngineOptions(**cfg.engine))
        self.log(f"[{cfg.name}] {len(todo)} items ({len(done)} already done)")
        with open(path, "a", encoding="utf-8") as f:
            for i, it in enumerate(todo, 1):
                t = time.perf_counter()
                try:
                    rec = self.run_item(sf, cfg, it)
                except Exception as e:  # record and continue
                    rec = {"id": it.id, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:],
                           "parsed": False, "compliant": False, "fully_valid": False}
                    if it.gold is not None:
                        rec["scores"] = score({}, it.gold)
                        rec["types"] = _types(it.schema)
                rec.update({"id": it.id, "config": cfg.name, "dataset": it.dataset, "schema_name": it.schema_name})
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                f.flush()
                self.log(f"[{cfg.name}] {i}/{len(todo)} {it.id} {time.perf_counter() - t:.1f}s "
                         f"parsed={rec.get('parsed')} compliant={rec.get('compliant')}" + (f" ERROR {rec['error'][:120]}" if rec.get("error") else ""))

    def run_item(self, sf: SchemaForge, cfg: RunConfig, it: D.Item) -> dict:
        if cfg.dataset == "jsb":
            return run_jsb_item(sf, it.schema, cfg.constrained, cfg.max_new_tokens)
        if cfg.strategy == "hf":
            return run_hf_item(sf, it, cfg)
        r = sf.extract(it.document, it.schema, strategy=cfg.strategy, prompt=PromptOptions(mode=cfg.mode, k=cfg.k),
                       constrained=cfg.constrained, max_new_tokens=cfg.max_new_tokens)
        rec = {"parsed": r.parsed, "compliant": r.compliant, "fully_valid": r.fully_valid, "errors": r.errors[:3],
               "post_errors": r.post_errors[:3], "grounding": r.grounding_rate, "metrics": r.metrics, "data": r.data}
        if not cfg.constrained:
            rec["text"] = r.text[:2000]
        if it.gold is not None:
            rec["scores"] = score(r.data if r.parsed else {}, it.gold)
            rec["types"] = _types(it.schema)
        if r.fields:
            rec["fields"] = [{k: f[k] for k in ("path", "type", "source", "ms", "prompt_tokens")} for f in r.fields]
        return rec

    # ---------------------------------------------------------------------------------
    def load_records(self, name: str) -> list[dict]:
        p = self.raw / f"{name}.jsonl"
        if not p.exists():
            return []
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def summarize(self, suite: str):
        out = {"meta": json.loads((self.raw / "meta.json").read_text()) if (self.raw / "meta.json").exists() else {}, "runs": {}}
        for cfg in SUITES[suite]:
            recs = self.load_records(cfg.name)
            if recs:
                out["runs"][cfg.name] = {"config": asdict(cfg), "summary": aggregate(recs)}
        for extra in ("micro", "jsb_support", "paraloq_stats"):
            p = self.raw / f"{extra}.json"
            if p.exists():
                out[extra] = json.loads(p.read_text())
        (self.raw / f"summary_{suite}.json").write_text(json.dumps(out, indent=1, default=str))
        return out


_types_cache: dict[str, dict] = {}


def _types(schema: dict) -> dict:
    key = json.dumps(schema, sort_keys=True)
    if key not in _types_cache:
        try:
            _types_cache[key] = leaf_types(deref_all(schema))
        except Exception:
            _types_cache[key] = {}
    return _types_cache[key]


# --------------------------------------------------------------------------------------
JSB_PROMPT = ("Write one realistic example JSON object that conforms to the JSON Schema below. "
              "Answer with the JSON only.\n\nJSON Schema:\n{schema}")


def run_jsb_item(sf: SchemaForge, schema: dict, constrained: bool, max_new_tokens: int) -> dict:
    eng = sf.engine
    text = chat(eng.tok, JSB_PROMPT.format(schema=json.dumps(schema, ensure_ascii=False, separators=(",", ":"))))
    ids = eng.tok.encode(text, add_special_tokens=False)
    m = Metrics()
    cache, h = eng.prefill_with_prefix(ids, 0, m)
    if constrained:
        root = compile_schema(schema)
        out = eng.generate_constrained(cache, h, root, max_new_tokens, m).decode("utf-8", errors="replace")
        try:
            data, parsed = json.loads(out), True
        except Exception:
            data, parsed = None, False
    else:
        out = eng.generate_free(cache, h, max_new_tokens, m)
        data, parsed = parse_free_json(out)
    eng.finish(m, cache)
    rep = validate(data, schema, parsed)
    return {"parsed": parsed, "compliant": rep.compliant, "fully_valid": rep.fully_valid, "errors": rep.errors[:3],
            "post_errors": rep.post_errors[:3], "metrics": m.to_dict(), "text": out[:1500]}


@torch.inference_mode()
def run_hf_item(sf: SchemaForge, it: D.Item, cfg: RunConfig) -> dict:
    """Baseline: HF model.generate(), unconstrained, same prompt as the single strategy."""
    eng = sf.engine
    flds = resolve_fields(deref_all(it.schema), sf.lib)
    prefix, rest = single_pass_prompt(eng.tok, it.schema, it.document, flds, PromptOptions(mode=cfg.mode, k=cfg.k))
    ids = eng.tok.encode(prefix + rest, add_special_tokens=False)
    x = torch.tensor([ids])
    t = time.perf_counter()
    out = sf.lm.model.generate(x, max_new_tokens=cfg.max_new_tokens, do_sample=False, eos_token_id=eng.vocab.eos_ids,
                               pad_token_id=eng.vocab.eos_ids[0])
    total = time.perf_counter() - t
    new = out[0, len(ids):].tolist()
    text = eng.tok.decode(new, skip_special_tokens=True)
    data, parsed = parse_free_json(text)
    types = _types(it.schema)
    rep = validate(data, it.schema, parsed, source=it.document, ground_strings=collect_strings(data, types) if parsed else None)
    metrics = {"total_time": total, "prefill_tokens": len(ids), "gen_tokens": len(new), "out_tokens": len(new),
               "hf_tok_s_incl_prefill": len(new) / total}
    rec = {"parsed": parsed, "compliant": rep.compliant, "fully_valid": rep.fully_valid, "errors": rep.errors[:3],
           "grounding": rep.grounding_rate, "metrics": metrics, "data": data, "text": text[:2000]}
    if it.gold is not None:
        rec["scores"] = score(data if parsed else {}, it.gold)
        rec["types"] = types
    return rec
