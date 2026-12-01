"""Write results/<device>.md and plots from raw benchmark results."""
from __future__ import annotations

import json
from pathlib import Path

from .metrics import aggregate
from .runner import SUITES, Bench

# reference categorical palette (light mode), fixed order; text never wears series colour
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _f(x, nd=2, pct=False):
    if x is None:
        return "–"
    if pct:
        return f"{100 * x:.1f}%"
    return f"{x:.{nd}f}"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
                         "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
    return plt


def _style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped(path, title, cats, series: dict, ylabel, fmt=lambda v: f"{v:.2f}", ylim=None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(cats) + 2), 3.4))
    n = len(series)
    w = 0.8 / n
    for i, ((name, vals), col) in enumerate(zip(series.items(), (S1, S2, S3))):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(cats))]
        bars = ax.bar(xs, [v or 0 for v in vals], width=w * 0.92, color=col, label=name)
        for b, v in zip(bars, vals):
            if v is not None:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt(v), ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(cats)), cats)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    _style(ax)
    if n > 1:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _hbars(path, title, labels, vals, xlabel, fmt=lambda v: f"{v:.1f}", series2=None, names=None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(labels) * (2 if series2 else 1) + 1.2))
    ys = list(range(len(labels)))[::-1]
    h = 0.38 if series2 else 0.7
    sets = [(vals, S1, 0)] + ([(series2, S2, 1)] if series2 else [])
    for vs, col, k in sets:
        yy = [y + (h / 2 if series2 and k == 0 else -h / 2 if series2 else 0) for y in ys]
        bars = ax.barh(yy, [v or 0 for v in vs], height=h * 0.92, color=col, label=(names or [None, None])[k])
        for b, v in zip(bars, vs):
            if v is not None:
                ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt(v), va="center", fontsize=8, color=INK2)
    ax.set_yticks(ys, labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    _style(ax, "x")
    if series2:
        ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _line(path, title, xs, ys, xlabel, ylabel):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(xs, ys, color=S1, linewidth=2, marker="o", markersize=6)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=INK2)
    ax.set_xticks(xs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, max(ys) * 1.2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(out_dir, device: str = "pc", suite: str = "full") -> Path:
    out_dir = Path(out_dir)
    b = Bench(out_dir, device=device)
    summ = b.summarize(suite)
    runs = summ["runs"]
    plots = out_dir / "plots" / device
    plots.mkdir(parents=True, exist_ok=True)
    recs = {c.name: b.load_records(c.name) for c in SUITES[suite]}

    def S(name):
        return runs.get(name, {}).get("summary", {})

    def F1(name, ids=None):
        r = recs.get(name) or []
        if ids is not None:
            r = [x for x in r if x["id"] in ids]
        a = aggregate(r) if r else {}
        return a.get("fields", {}).get("overall", {}).get("f1"), a

    L = []
    meta = summ.get("meta", {})
    L.append(f"# schemaforge benchmark results: `{device}`\n")
    L.append(f"Suite `{suite}`, started {meta.get('started', '?')}. Platform: {meta.get('platform', '?')} ({meta.get('machine', '?')}), "
             f"{meta.get('processor', '')}. torch {meta.get('torch', '?')}, transformers {meta.get('transformers', '?')}, "
             f"{meta.get('threads', '?')} torch threads. Model: Qwen3.5-0.8B, fp32 weights unless noted, CPU only, greedy decoding.\n")

    # ---- headline -------------------------------------------------------------------
    L.append("## Headline\n")
    L.append("| Run | Docs | Parse | Schema compliance | Field F1 | Grounding | p50 latency (s) | p95 latency (s) | TTFT p50 (s) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name in ("ex_single_free", "ex_hf_generate", "ex_single", "ex_fieldwise", "pq_single_free", "pq_single", "pq_fieldwise",
                 "jsb_free", "jsb_constrained"):
        s = S(name)
        if not s:
            continue
        sp = s.get("speed", {})
        L.append(f"| `{name}` | {s['n']} | {_f(s['parse_rate'], pct=True)} | {_f(s['compliance_rate'], pct=True)} | "
                 f"{_f(s.get('fields', {}).get('overall', {}).get('f1'))} | {_f(s.get('grounding_rate'), pct=True)} | "
                 f"{_f(sp.get('latency_p50_s'), 1)} | {_f(sp.get('latency_p95_s'), 1)} | {_f(sp.get('ttft_p50_s'), 1)} |")
    L.append("\n`ex_*` = the 30 hand-labelled documents in `examples/`; `pq_*` = paraloq/json_data_extraction rows; `jsb_*` = "
             "JSONSchemaBench schemas (generation from the schema alone, no gold values). `_free` = same prompt, unconstrained "
             "decoding (our loop); `ex_hf_generate` = HF `model.generate()` baseline on 10 of the documents. Schema compliance "
             "counts the keywords the decoder enforces; pattern/min/max/format are post-checked and reported below.\n")

    # compliance plot
    cats, con, free = [], [], []
    for label, c, f in (("examples", "ex_single", "ex_single_free"), ("paraloq", "pq_single", "pq_single_free"),
                        ("JSONSchemaBench", "jsb_constrained", "jsb_free")):
        if S(c) and S(f):
            cats.append(label)
            con.append(S(c)["compliance_rate"])
            free.append(S(f)["compliance_rate"])
    if cats:
        _grouped(plots / "compliance.png", "Schema compliance: constrained vs prompt-only", cats,
                 {"constrained": con, "unconstrained": free}, "share of outputs", fmt=lambda v: f"{100 * v:.0f}%", ylim=(0, 1.12))
        L.append(f"![compliance](plots/{device}/compliance.png)\n")

    L.append("### Post-checked keywords (not enforced while decoding)\n")
    L.append("| Run | Fully valid incl. pattern / min / max / format |")
    L.append("|---|---|")
    for name in ("ex_single", "ex_fieldwise", "pq_single", "pq_fieldwise", "jsb_constrained"):
        if S(name):
            L.append(f"| `{name}` | {_f(S(name)['full_valid_rate'], pct=True)} |")
    L.append("")

    # ---- strategy + prompt library -------------------------------------------------------
    L.append("## Accuracy: strategy and prompt library\n")
    sub_ids = {r["id"] for r in recs.get("pl_fieldwise_k0", [])} or None
    rows = [("no cards (path only)", "pl_single_none", "pl_fieldwise_none"),
            ("type hints only (k=0)", "pl_single_k0", "pl_fieldwise_k0"),
            ("hints + 1-shot (k=1)", "ex_single", "ex_fieldwise"),
            ("hints + 3-shot (k=3)", None, "pl_fieldwise_k3")]
    L.append(f"Field-level micro F1 on the same {len(sub_ids) if sub_ids else '?'} documents (3 per schema). The single-pass "
             "field guide carries at most one example per field, so k=3 applies to field-wise only.\n")
    L.append("| Prompt | single F1 | fieldwise F1 | single P / R | fieldwise P / R |")
    L.append("|---|---|---|---|---|")
    cats, sv, fv = [], [], []
    for label, sname, fname in rows:
        s_f1, sa = F1(sname, sub_ids) if sname else (None, {})
        f_f1, fa = F1(fname, sub_ids) if fname else (None, {})
        so, fo = sa.get("fields", {}).get("overall", {}), fa.get("fields", {}).get("overall", {})
        if s_f1 is None and f_f1 is None:
            continue
        cats.append(label.split(" (")[0].replace("hints + ", "+").replace("type hints only", "hints only"))
        sv.append(s_f1)
        fv.append(f_f1)
        L.append(f"| {label} | {_f(s_f1)} | {_f(f_f1)} | {_f(so.get('precision'))} / {_f(so.get('recall'))} | "
                 f"{_f(fo.get('precision'))} / {_f(fo.get('recall'))} |")
    if cats:
        _grouped(plots / "f1_prompt.png", "Field F1 by prompt-library setting", cats, {"single": sv, "fieldwise": fv}, "micro F1", ylim=(0, 1.08))
        L.append(f"\n![f1 by prompt](plots/{device}/f1_prompt.png)\n")
    sF, fF = S("ex_single").get("fields"), S("ex_fieldwise").get("fields")
    if sF and fF:
        L.append(f"On all 30 documents (k=1): single F1 **{_f(sF['overall']['f1'])}**, fieldwise F1 **{_f(fF['overall']['f1'])}**.\n")
        types = sorted(set(sF["by_type"]) | set(fF["by_type"]), key=lambda t: -(fF["by_type"].get(t, {}).get("tp", 0) + fF["by_type"].get(t, {}).get("fn", 0)))
        L.append("### F1 by field type (all 30 documents, k=1)\n")
        L.append("| Type | gold values | single F1 | fieldwise F1 |")
        L.append("|---|---|---|---|")
        for t in types:
            a, c = sF["by_type"].get(t, {}), fF["by_type"].get(t, {})
            L.append(f"| {t} | {c.get('tp', 0) + c.get('fn', 0)} | {_f(a.get('f1'))} | {_f(c.get('f1'))} |")
        _hbars(plots / "f1_by_type.png", "Field F1 by card type", types, [sF["by_type"].get(t, {}).get("f1") for t in types], "micro F1",
               fmt=lambda v: f"{v:.2f}", series2=[fF["by_type"].get(t, {}).get("f1") for t in types], names=["single", "fieldwise"])
        L.append(f"\n![f1 by type](plots/{device}/f1_by_type.png)\n")

    # ---- speed ------------------------------------------------------------------------------
    L.append("## Speed\n")
    L.append("| Run | prefill tok/s | decode tok/s (output tokens / decode time) | decode step (ms) | forward passes / doc | "
             "jump-forward share | mask ms / token | argmax-first hit | mask-cache hit | sparse-head steps | peak RSS (MB) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in ("ex_single", "ex_fieldwise", "ex_single_free", "pq_single", "pq_fieldwise", "jsb_constrained", "int8_single", "int8_fieldwise"):
        sp = S(name).get("speed")
        if not sp:
            continue
        L.append(f"| `{name}` | {_f(sp.get('prefill_tok_s'), 1)} | {_f(sp.get('decode_tok_s'), 2)} | {_f(sp.get('decode_step_ms'), 0)} | "
                 f"{_f(sp.get('forward_passes_mean'), 1)} | {_f(sp.get('forced_share'), pct=True)} | {_f(sp.get('mask_ms_per_token'), 3)} | "
                 f"{_f(sp.get('argmax_first_hit_rate'), pct=True)} | {_f(sp.get('mask_cache_hit_rate'), pct=True)} | "
                 f"{_f(sp.get('sparse_step_share'), pct=True)} | {_f(sp.get('peak_rss_mb'), 0)} |")
    hf = recs.get("ex_hf_generate") or []
    if hf:
        ids = {r["id"] for r in hf}
        ours = [r for r in recs.get("ex_single_free", []) if r["id"] in ids]
        if ours:
            import numpy as np

            h_t = np.mean([r["metrics"]["total_time"] for r in hf])
            o_t = np.mean([r["metrics"]["total_time"] for r in ours])
            h_tok = sum(r["metrics"]["out_tokens"] for r in hf) / sum(r["metrics"]["total_time"] for r in hf)
            o_tok = sum(r["metrics"]["out_tokens"] for r in ours) / sum(r["metrics"]["total_time"] for r in ours)
            L.append(f"\nBaseline on the same {len(hf)} documents, unconstrained: HF `generate()` {h_t:.1f} s/doc "
                     f"({h_tok:.2f} output tok/s incl. prefill) vs our loop {o_t:.1f} s/doc ({o_tok:.2f} tok/s incl. prefill). "
                     f"Constrained single-pass on all 30 docs: {_f(S('ex_single').get('speed', {}).get('latency_mean_s'), 1)} s/doc.\n")

    # ablations
    L.append("### Speed ablations (each optimization turned off on its own)\n")
    for strat, base, names, label in (
        ("fieldwise", "abl_fw_all_on", ["abl_fw_no_jump_forward", "abl_fw_no_token_healing", "abl_fw_no_sparse_head", "abl_fw_no_argmax_first",
                                         "abl_fw_no_mask_cache", "abl_fw_no_snapshot_reuse", "abl_fw_all_off"], "5 documents, 1 per schema"),
        ("single", "abl_single_all_on", ["abl_single_no_jump_forward", "abl_single_no_token_healing", "abl_single_no_prefix_cache", "abl_single_all_off"], "10 documents, 2 per schema"),
    ):
        b0 = S(base).get("speed")
        if not b0:
            continue
        L.append(f"**{strat}** ({label})\n")
        L.append("| Variant | mean s/doc | vs all-on | decode forwards / doc | prefill tokens / doc | mask ms / token | head ms / step | F1 |")
        L.append("|---|---|---|---|---|---|---|---|")
        labels, vals = [], []
        for n in [base] + names:
            sp = S(n).get("speed")
            if not sp:
                continue
            f1 = S(n).get("fields", {}).get("overall", {}).get("f1")
            ratio = sp["latency_mean_s"] / b0["latency_mean_s"]
            L.append(f"| `{n}` | {_f(sp['latency_mean_s'], 1)} | {ratio:.2f}× | {_f(sp.get('decode_forwards_mean'), 1)} | "
                     f"{_f(sp.get('prefill_tokens_mean'), 0)} | {_f(sp.get('mask_ms_per_token'), 3)} | {_f(sp.get('head_ms_per_step'), 1)} | {_f(f1)} |")
            labels.append(n.replace("abl_fw_", "").replace("abl_single_", "").replace("_", " "))
            vals.append(sp["latency_mean_s"])
        _hbars(plots / f"ablation_{strat}.png", f"{strat}: seconds per document", labels, vals, "mean seconds per document")
        L.append(f"\n![ablation {strat}](plots/{device}/ablation_{strat}.png)\n")

    # int8
    if S("int8_fieldwise") or S("int8_single"):
        L.append("### int8 dynamic quantization (transformer body; output layer stays fp32)\n")
        sub = {r["id"] for r in recs.get("int8_fieldwise", [])} or sub_ids
        L.append("| Strategy | fp32 F1 | int8 F1 | fp32 s/doc | int8 s/doc |")
        L.append("|---|---|---|---|---|")
        for strat, fp, q in (("fieldwise", "ex_fieldwise", "int8_fieldwise"), ("single", "ex_single", "int8_single")):
            fpf, fpa = F1(fp, sub)
            qf, qa = F1(q)
            L.append(f"| {strat} | {_f(fpf)} | {_f(qf)} | {_f(fpa.get('speed', {}).get('latency_mean_s'), 1)} | "
                     f"{_f(qa.get('speed', {}).get('latency_mean_s'), 1)} |")
        L.append("")

    # micro
    mi = summ.get("micro")
    if mi:
        L.append("## Micro-benchmarks\n")
        th = mi.get("threads") or []
        if th:
            L.append("| torch threads | prefill tok/s (256-token prompt) | decode step incl. output layer (ms) | decode tok/s |")
            L.append("|---|---|---|---|")
            for r in th:
                L.append(f"| {r['threads']} | {r['prefill_tok_s']:.1f} | {r['decode_step_ms']:.0f} | {r['decode_tok_s']:.2f} |")
            _line(plots / "threads_decode.png", "Decode tok/s vs threads", [r["threads"] for r in th], [r["decode_tok_s"] for r in th], "torch threads", "tokens / s")
            _line(plots / "threads_prefill.png", "Prefill tok/s vs threads", [r["threads"] for r in th], [r["prefill_tok_s"] for r in th], "torch threads", "tokens / s")
            L.append(f"\n![threads decode](plots/{device}/threads_decode.png) ![threads prefill](plots/{device}/threads_prefill.png)\n")
        dt = mi.get("dtype") or {}
        if dt:
            L.append("| Weights | prefill tok/s (128 tokens) | decode step (ms) | decode tok/s |")
            L.append("|---|---|---|---|")
            for k, r in dt.items():
                L.append(f"| {k} | {r['prefill_tok_s']:.1f} | {r['decode_step_ms']:.0f} | {r['decode_tok_s']:.2f} |")
            L.append("")
        hd = mi.get("head") or {}
        if hd:
            L.append("Output layer (1024 × 248,320): dense " + f"{hd['dense_ms']:.1f} ms; scoring only the allowed rows: "
                     + ", ".join(f"{k.split('_')[1]} rows {v:.2f} ms" for k, v in hd.items() if k.startswith("sparse")) + ".\n")
        for key in ("snapshot_100", "snapshot"):
            sn = mi.get(key)
            if sn:
                L.append(f"Cache snapshot after a {sn['doc_tokens']}-token document: {sn['cache_mb']:.1f} MB, deepcopy {sn['copy_ms']:.1f} ms.\n")
        mk = mi.get("masks") or {}
        if mk:
            L.append("| Decoder state | allowed tokens | cold mask (ms) | cached (ms) | trie walk only (ms) |")
            L.append("|---|---|---|---|---|")
            for k, r in mk.items():
                L.append(f"| {k} | {r['allowed']:,} | {r['cold_ms']:.2f} | {r['cached_ms']:.3f} | {r['trie_only_ms']:.1f} |")
            L.append("")

    js = summ.get("jsb_support")
    if js:
        L.append("## JSONSchemaBench: share of schemas the decoder supports\n")
        L.append("| Subset | schemas | supported | rate | most common unsupported reasons |")
        L.append("|---|---|---|---|---|")
        tot = sup = 0
        for k, v in js.items():
            if "schemas" not in v:
                continue
            tot += v["schemas"]
            sup += v["supported"]
            reasons = "; ".join(f"{r} ({c})" for r, c in v.get("top_unsupported", []))
            L.append(f"| {k} | {v['schemas']} | {v['supported']} | {_f(v['rate'], pct=True)} | {reasons} |")
        if tot:
            L.append(f"| **all** | {tot} | {sup} | {_f(sup / tot, pct=True)} | |")
        L.append("")
    ps = summ.get("paraloq_stats")
    if ps:
        L.append(f"paraloq: {ps['rows']} rows, {ps['supported']} with supported schemas, {ps['short_and_supported']} short enough "
                 "(text ≤ 1,500 chars, schema ≤ 3,000 chars); a fixed random sample of 10 of those was run.\n")

    errs = {n: S(n).get("errors") for n in runs if S(n).get("errors")}
    if errs:
        L.append(f"Runs with item-level exceptions (counted as failures above): {errs}\n")
    p = out_dir / f"{device}.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p
