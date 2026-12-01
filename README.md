# Schemaforge

**A CPU inference engine for structured output generation.**

[![docs](https://img.shields.io/website?url=https%3A%2F%2Fakhilvaidya91.github.io%2Fschemaforge%2F&label=docs&up_message=online&down_message=offline)](https://akhilvaidya91.github.io/schemaforge/)
[![docs build](https://github.com/AkhilVaidya91/schemaforge/actions/workflows/docs.yml/badge.svg?branch=main&event=push)](https://github.com/AkhilVaidya91/schemaforge/actions/workflows/docs.yml)
[![build](https://github.com/AkhilVaidya91/schemaforge/actions/workflows/build.yml/badge.svg)](https://github.com/AkhilVaidya91/schemaforge/actions/workflows/build.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](pyproject.toml)
[![model](https://img.shields.io/badge/model-Qwen3.5--0.8B-orange)](https://huggingface.co/Qwen/Qwen3.5-0.8B)

Schemaforge serves a small language model (Qwen3.5-0.8B) so that every response is valid JSON
that follows a given JSON Schema. The guarantee comes from how tokens are decoded, not from
prompting or retries. It ships its own generation loop on top of PyTorch and `transformers`, a
byte-level constrained decoder, and a prompt library tuned for small models. You can use it as a
Python library, a CLI, or a REST service.

The flagship workload is **document → JSON extraction**. Give it a document and a schema; you get
back JSON that **always parses and always follows the schema's structure**.

```
pip install dist/schemaforge-0.1.0-py3-none-any.whl
schemaforge download                                   # fetch Qwen3.5-0.8B
schemaforge extract --schema examples/invoice.schema.json --doc examples/invoice/001.txt
schemaforge serve                                      # REST API on :8000
schemaforge bench --suite smoke                        # or --suite full
```

```python
from schemaforge import SchemaForge, PromptOptions

sf = SchemaForge()                                     # fp32, CPU
r = sf.extract(document, schema, strategy="fieldwise", prompt=PromptOptions(k=1))
r.data, r.compliant, r.metrics                         # JSON, schema check, timing metrics
```

## What the engine does

| Layer | What it does |
|---|---|
| **Constrained decoder** | Compiles the JSON Schema into a byte-level state machine. At every step it masks the 248,320-token vocabulary to the tokens that keep the output valid, so invalid structure cannot be generated. |
| **Inference loop** | Our own prefill/decode loop with explicit cache control. **Jump-forward** feeds text the schema forces (keys, punctuation, enum tails) in one forward pass, with **token healing** at the boundary so the model keeps its own tokenization. **Sparse output layer** scores only the allowed rows when few tokens are possible. **Argmax-first masking** and a **mask cache** keep masking under a millisecond. Prefix and document snapshots of the hybrid DeltaNet/attention cache are reused across requests and fields. |
| **Generation strategies** | `single` decodes the whole object in one pass. `fieldwise` prefills the document once, snapshots the cache, and decodes one field at a time from that snapshot, each with its own focused prompt. |
| **Prompt library** | A prompt card for every field: an instruction, a type hint and few-shot examples, chosen from 17 built-in types (dates, money, emails, enums, …) or your own. |
| **Validation** | `jsonschema` validation that separates enforced from post-checked keywords, plus a grounding check that extracted strings appear in the source. |

## Architecture

```mermaid
flowchart TD
    IN["Request: document + JSON Schema"] --> PL["Prompt library<br/>card per field: instruction, type hint, k-shot examples"]
    IN --> IR["Schema compiler<br/>JSON Schema → node graph"]
    PL --> ST{"Strategy"}
    ST -->|single| P1["Prefill system + schema + document<br/>(prefix cache)"]
    ST -->|fieldwise| P2["Prefill document once → snapshot S_doc<br/>restore S_doc for each field"]
    P1 --> LOOP
    P2 --> LOOP
    IR --> FSM["Byte-level JSON state machine"]
    subgraph LOOP["Decode loop (engine.py)"]
        direction TB
        H["Qwen3.5-0.8B body → hidden state"] --> M["Masker: allowed tokens<br/>(class masks, trie walk, mask cache)"]
        M --> O["Output layer<br/>sparse W[allowed]·h or dense + argmax-first"]
        O --> T["Greedy token"]
        T --> J{"Forced text?"}
        J -->|yes| JF["Jump-forward: one forward pass"]
        J -->|no| H
        JF --> H
    end
    FSM <--> M
    LOOP --> AS["Assemble fields → JSON"]
    AS --> V["Validate: jsonschema + grounding"]
    V --> OUT["Response: JSON + metrics"]
```

### Supported schema subset
* **Enforced while decoding**: all JSON types and type lists, `properties`/`required` (declared key
  order, optional keys skippable, no extra keys), `enum`/`const`, `anyOf`/`oneOf` over simple types,
  `items`, `minItems`/`maxItems`, `minLength`/`maxLength`, non-recursive `$ref`/`$defs`, and `allOf`
  merging. Output is compact JSON. Strings are capped at 300 characters and numbers at 18 digits,
  which is stricter than the schema, so the output stays valid.
* **Checked only after generation**: `pattern`, `minimum`/`maximum`, `format`, `multipleOf` and
  `uniqueItems`. These are reported separately as "fully valid".
* **Not supported**: recursive schemas, `patternProperties`, `if`/`then`/`else`, `not` and tuple
  `items`/`prefixItems`. These raise a clear `UnsupportedSchemaError`.

## Results

RESULTS_PLACEHOLDER

## Documentation

Sphinx sources are in `docs/`. Build them locally with:

```
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

`.github/workflows/docs.yml` builds the docs and deploys them to GitHub Pages on every push to `main`.
To use it, enable Pages with source "GitHub Actions" in the repository settings.

## Repository layout

```
src/schemaforge/   model.py engine.py cache.py sparse_head.py validate.py core.py api.py cli.py
                   constrain/ prompts/ strategies/ bench/
examples/          5 schemas × 6 hand-labelled documents (gold JSON next to each .txt)
tests/             FSM + Hypothesis property tests, masker vs trie-walk equality, cache tests on the
                   real model (multi-token prefill into a populated cache), prompts, metrics, API
docs/              Sphinx documentation (MyST Markdown, autodoc, Mermaid)
scripts/           build_wheel.ps1, board_setup.sh, bench_board.sh (aarch64 boards)
results/           pc.md (+ plots/, raw/ per-item JSONL)
```

Tests: run `pytest`. Set `SCHEMAFORGE_SKIP_MODEL=1` to skip the tests that load the model.

## Limitations and future work
* CPU only. The 0.8B model runs in fp32, and decoding is memory-bandwidth bound (about 2 GB of
  weights read per token). bf16 is much slower on CPUs without native bf16 matrix multiply.
* Greedy decoding only. Token healing only re-opens the last forced token; a forced token in the
  middle of the forced text can still differ from the model's preferred tokenization.
* The `examples/` set is small (30 hand-written documents). The paraloq and JSONSchemaBench runs
  are samples (10 and 24 items) because of CPU time.
* Future work: NPU via QNN / ExecuTorch, GPU via OpenCL, larger Qwen3.5 models (2B and 4B share the
  architecture), `fieldwise --repair`, and a board run (`scripts/bench_board.sh`) for aarch64 numbers.

Model: Qwen3.5-0.8B (Apache-2.0). Data: paraloq/json_data_extraction (Apache-2.0), JSONSchemaBench.
