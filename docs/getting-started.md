# Getting started

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # install the CPU build first
pip install schemaforge-0.1.0-py3-none-any.whl      # or: pip install -e ".[dev,bench]"
schemaforge download                                 # Qwen3.5-0.8B into the Hugging Face cache
```

With uv, `uv sync` / `uv pip install -e .` picks the CPU build automatically (configured in
`pyproject.toml`).

Requirements: Python 3.10 or later, a CPU build of PyTorch, and `transformers>=5.8,<6`. Install
torch from the CPU index before the package: on Linux, a plain `pip install` takes torch from PyPI,
whose wheels pull in about 3 GB of CUDA libraries (`nvidia-*`, `triton`) this project never uses. The model
needs about 3.5 GB of RAM in fp32.

## Extract JSON from a document

```bash
schemaforge extract --schema examples/invoice.schema.json \
                    --doc examples/invoice/001.txt --strategy fieldwise --metrics
```

The JSON goes to stdout. A schema check line goes to stderr, along with timing when you pass
`--metrics`. The exit code is 0 when the output complies with the schema.

## From Python

```python
import json
from schemaforge import SchemaForge, PromptOptions, EngineOptions

sf = SchemaForge(engine_options=EngineOptions(jump_forward=True))
schema = json.load(open("examples/invoice.schema.json"))
r = sf.extract(open("examples/invoice/001.txt").read(), schema,
               strategy="fieldwise", prompt=PromptOptions(k=1))
print(r.data)            # dict that follows the schema
print(r.compliant)       # True: the enforced keywords hold
print(r.fully_valid)     # also passes pattern / min / max / format
print(r.metrics["total_time"], r.metrics["decode_tok_s"])
```

## Inspect the prompts

```bash
schemaforge prompts show --schema examples/invoice.schema.json --render
schemaforge prompts lint
```
