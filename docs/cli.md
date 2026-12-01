# Command line

| Command | What it does |
|---|---|
| `schemaforge download` | Fetch Qwen3.5-0.8B into the Hugging Face cache |
| `schemaforge extract --schema S --doc D` | Extract JSON (options below) |
| `schemaforge prompts show --schema S [--render]` | Print the card chosen for every field and where it came from |
| `schemaforge prompts lint [--schema S]` | Check that card examples validate |
| `schemaforge serve [--host H] [--port P] [--int8]` | Start the REST API |
| `schemaforge bench --suite smoke\|full --device NAME` | Run benchmarks (resumable) and write `results/NAME.md` |
| `schemaforge report --device NAME` | Rewrite the report from raw results |

## `extract` options

| Option | Meaning |
|---|---|
| `--strategy fieldwise\|single` | Generation strategy (default `fieldwise`) |
| `--k N` | Few-shot examples per field |
| `--no-cards` | Disable the prompt library (field path only) |
| `--unconstrained` | Single strategy without the constrained decoder |
| `--prompt-lib DIR` | Extra type cards (`*.yaml`) |
| `--dtype fp32\|bf16`, `--int8`, `--threads N` | Model options |
| `--no-jump-forward`, `--no-token-healing`, `--no-sparse-head`, `--no-argmax-first`, `--no-mask-cache`, `--no-snapshot-reuse` | Turn off individual optimizations |
| `--metrics` | Print timing metrics to stderr |
