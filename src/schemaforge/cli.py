"""Command line: download / extract / prompts show|lint / serve / bench / report."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help="Prompt-guided, schema-constrained JSON extraction with Qwen3.5-0.8B on CPU.")
prompts_app = typer.Typer(help="Inspect and lint the prompt library.")
app.add_typer(prompts_app, name="prompts")


def _read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


@app.command()
def download(model: str = typer.Option(None, help="Hugging Face model id")):
    """Fetch the Qwen3.5-0.8B weights and tokenizer into the Hugging Face cache."""
    from .model import DEFAULT_MODEL, download as dl

    path = dl(model or DEFAULT_MODEL)
    typer.echo(path)


@app.command()
def extract(
    schema: Path = typer.Option(..., exists=True, help="JSON Schema file"),
    doc: Path = typer.Option(..., exists=True, help="Document text file ('-' not supported)"),
    strategy: str = typer.Option("fieldwise", help="fieldwise | single"),
    k: int = typer.Option(1, help="few-shot examples per field"),
    no_cards: bool = typer.Option(False, help="disable the prompt library (field path only)"),
    unconstrained: bool = typer.Option(False, help="single strategy without the constrained decoder"),
    prompt_lib: Optional[Path] = typer.Option(None, help="directory of extra type cards (*.yaml)"),
    dtype: str = typer.Option("fp32", help="fp32 | bf16"),
    int8: bool = typer.Option(False, help="int8 dynamic quantization of the transformer body"),
    threads: Optional[int] = typer.Option(None, help="torch threads"),
    metrics: bool = typer.Option(False, "--metrics", help="print timing metrics to stderr"),
    no_jump_forward: bool = typer.Option(False), no_token_healing: bool = typer.Option(False),
    no_sparse_head: bool = typer.Option(False),
    no_argmax_first: bool = typer.Option(False), no_mask_cache: bool = typer.Option(False),
    no_snapshot_reuse: bool = typer.Option(False),
):
    """Extract JSON from a document; prints the JSON (always parses, follows the schema's structure)."""
    from .core import SchemaForge
    from .engine import EngineOptions
    from .prompts import PromptOptions

    opts = EngineOptions(jump_forward=not no_jump_forward, token_healing=not no_token_healing, sparse_head=not no_sparse_head, argmax_first=not no_argmax_first,
                         mask_cache=not no_mask_cache, snapshot_reuse=not no_snapshot_reuse)
    sf = SchemaForge(dtype=dtype, int8=int8, threads=threads, engine_options=opts, prompt_lib=str(prompt_lib) if prompt_lib else None)
    r = sf.extract(Path(doc).read_text(encoding="utf-8"), _read_json(schema), strategy=strategy,
                   prompt=PromptOptions(mode="none" if no_cards else "cards", k=k), constrained=not unconstrained)
    typer.echo(json.dumps(r.data, ensure_ascii=False, indent=2) if r.parsed else r.text)
    status = "valid" if r.compliant else "INVALID: " + "; ".join(r.errors)
    typer.echo(f"[schema: {status}" + (f"; post-checks: {'; '.join(r.post_errors)}" if r.post_errors else "") + "]", err=True)
    if metrics:
        m = r.metrics
        keep = ("total_time", "ttft", "prefill_tokens", "prefill_tok_s", "decode_tok_s", "forward_passes", "out_tokens",
                "forced_share", "mask_ms_per_token", "peak_rss_mb", "cache_bytes")
        typer.echo(json.dumps({k: m.get(k) for k in keep}, indent=1), err=True)
    raise typer.Exit(0 if r.compliant else 1)


@prompts_app.command("show")
def prompts_show(schema: Path = typer.Option(..., exists=True), k: int = typer.Option(1),
                 prompt_lib: Optional[Path] = typer.Option(None), render: bool = typer.Option(False, help="print the full field prompt")):
    """Print the prompt card chosen for every field and where it came from."""
    from .constrain.schema_ir import deref_all
    from .prompts import PromptOptions
    from .prompts.cards import library_with
    from .prompts.render import field_prompt_text
    from .prompts.resolve import resolve_fields

    lib = library_with(prompt_lib)
    fields = resolve_fields(deref_all(_read_json(schema)), lib)
    for rf in fields:
        cards = [rf.card] + (rf.item_cards or [])
        for c in cards:
            ex = next((e for e in c.examples if e.source), None)
            typer.echo(f"{c.path}")
            typer.echo(f"  type:        {c.type_name}   (from {c.source})")
            typer.echo(f"  instruction: {c.instruction}")
            typer.echo(f"  hint:        {c.type_hint}")
            if ex:
                typer.echo(f"  example:     {ex.source!r} -> {json.dumps(ex.value, ensure_ascii=False)}")
            if c.enum_notes:
                typer.echo(f"  enum:        {c.enum_notes}")
        if render:
            typer.echo("  --- prompt ---")
            typer.echo("  " + field_prompt_text(rf, PromptOptions(k=k)).replace("\n", "\n  "))


@prompts_app.command("lint")
def prompts_lint(prompt_lib: Optional[Path] = typer.Option(None), schema: Optional[Path] = typer.Option(None)):
    """Check that every card's example values validate against that card's type schema."""
    from .prompts.cards import library_with
    from .prompts.resolve import lint_library, lint_schema_cards

    lib = library_with(prompt_lib)
    problems = lint_library(lib)
    if schema:
        problems += lint_schema_cards(_read_json(schema))
    for p in problems:
        typer.echo(p)
    typer.echo(f"{len(lib.names())} types, {sum(len(lib.get(n).examples) for n in lib.names())} examples, {len(problems)} problems")
    raise typer.Exit(1 if problems else 0)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, threads: Optional[int] = None, int8: bool = False):
    """Start the REST API (POST /extract, GET /health, POST /prompts/show)."""
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(threads=threads, int8=int8), host=host, port=port)


@app.command()
def bench(suite: str = typer.Option("smoke", help="smoke | full"), device: str = typer.Option("pc"),
          out: Path = typer.Option(Path("results")), examples: Optional[Path] = None, threads: Optional[int] = None,
          only: Optional[str] = typer.Option(None, help="comma-separated run names"), no_micro: bool = False,
          report: bool = typer.Option(True, help="write results/<device>.md afterwards")):
    """Run a benchmark suite (resumable: finished items are skipped)."""
    from .bench.runner import Bench

    def log(msg):
        print(msg, flush=True)

    b = Bench(out, device=device, examples=str(examples) if examples else None, threads=threads, log=log)
    b.run_suite(suite, only=only.split(",") if only else None, micro=not no_micro)
    if report:
        from .bench.report import write_report

        p = write_report(out, device, suite)
        typer.echo(f"report: {p}")


@app.command()
def report(device: str = "pc", suite: str = "full", out: Path = Path("results")):
    """(Re)write results/<device>.md and plots from raw benchmark results."""
    from .bench.report import write_report

    typer.echo(write_report(out, device, suite))


def main():  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
