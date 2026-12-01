# schemaforge: prompt-guided, schema-constrained JSON generation on CPU

**Model:** Qwen3.5-0.8B (Apache-2.0).
**Development:** your Windows PC, CPU only.
**Inference and benchmarks:** the CPU of a Qualcomm Dragonwing IQ-9075 (Ubuntu 24.04, aarch64).
**Stack:** PyTorch and Hugging Face transformers.
**Kind of project:** a resume project for a grad student. It must work end to end and report measured results; it is not a research or production system.

---

## 1. What it is

`schemaforge` is a pip-installable library and CLI. You give it a document and a JSON Schema. It returns JSON that **always parses and always follows the schema's structure**.

It has three parts:
1. **Prompt library.** For each part of the JSON being generated, the library supplies a short "prompt card": what the field means, what its data type looks like, and a few examples of correct values (few-shot). Cards come from a built-in library of types (dates, money, emails, enums, …), and you can add your own.
2. **Constrained decoder.** A byte-level JSON state machine built from the schema decides, at each step, which tokens are allowed. Disallowed tokens are masked out, so the model cannot produce invalid structure.
3. **CPU inference loop.** Our own generation loop on top of `transformers`. It controls the model's cache directly, reuses the document's cached state across fields, skips decode steps for text the schema forces, and computes scores only for the allowed tokens when there are few of them.

```
pip install schemaforge-<ver>-py3-none-any.whl
schemaforge download                                   # fetch Qwen3.5-0.8B
schemaforge extract --schema invoice.schema.json --doc invoice.txt --strategy fieldwise
schemaforge prompts show --schema invoice.schema.json  # print the prompt card chosen for each field
schemaforge serve                                      # REST API
schemaforge bench --suite smoke
```

| We write | We reuse |
|---|---|
| Prompt library: type cards, few-shot examples, templates, how a card is chosen | `Qwen3_5ForCausalLM` (transformers) |
| Generation loop with explicit cache control; scoring only the allowed tokens | Model cache (`DynamicCache`), tokenizer, chat template |
| Schema → JSON state machine → token masks; jump-forward | `jsonschema`, Jinja2, FastAPI, Typer |
| Single-pass and field-wise strategies, JSON assembly | |
| Validation, check that values appear in the source, benchmarks, report | |

---

## 2. Facts the design depends on (researched 2026-11-30)

### Qwen3.5-0.8B (from its `config.json`)
- **Architecture:** a hybrid of **24 layers**, arranged as 6 repeats of (3 Gated DeltaNet linear-attention layers + 1 gated full-attention layer).
- **Size:** hidden size 1024, feed-forward size 3584.
- **Full-attention layers:** 8 query heads and 2 KV heads, head dim 256, partial RoPE (25% of dims), rope θ = 1e7.
- **DeltaNet layers:** 16 key heads and 16 value heads, head dim 128, convolution kernel size 4.
- **Vocabulary:** **248,320 tokens**, with tied embeddings. The output layer has 1024 × 248,320 ≈ **254M weights**, roughly a third of the model's compute for each token. That is why we score only the allowed tokens (§5.6).
- **Weights:** about 1.6 GB in bf16 (the checkpoint includes a vision tower, which we don't load). About 3 GB in fp32. Both fit comfortably on the PC and the board.
- **"Thinking" mode** is on by default. We turn it off with `enable_thinking=False` in the chat template.

### What the cache looks like
- Only the **6 attention layers** keep a KV cache that grows with every token: 2 heads × 256 × (K + V) × 6 layers, about 12 KB per token in bf16.
- The **18 DeltaNet layers** keep a **fixed-size** state: 18 × 16 × 128 × 128 values in fp32 (about 19 MB), plus a small convolution state.
- Copying a snapshot of the whole cache costs only tens of MB. That makes the **field-wise strategy** affordable: process the document once, then restart from that snapshot for every field.

### transformers (checked against version 5.24.1)
- `Qwen3_5ForCausalLM` loads the text model alone.
- The DeltaNet layer reads `cache.get_conv_state` and `cache.get_recurrent_state`:
  - **one new token** uses `torch_recurrent_gated_delta_rule`
  - **several new tokens with a cache present** use `torch_chunk_gated_delta_rule(initial_state=…)`
- The several-tokens path is the one fixed in PR #45513. Before the fix, the DeltaNet state silently reset. We send several tokens into a populated cache whenever we prefill a field prompt or jump forward, so we **pin `transformers>=5.8,<6`** and test that path ourselves (§8).
- On CPU, transformers uses plain PyTorch fallbacks for the DeltaNet kernels. Nothing needs CUDA or Triton.

### Machines
| | Development PC | Inference board |
|---|---|---|
| Machine | Windows 11, Ryzen 5 5500U (6 cores, x86-64) | Qualcomm Dragonwing IQ-9075, 8-core Kryo Gen 6 (aarch64) |
| RAM / free disk | 15 GB / about 13 GB | 36 GB / 128 GB storage |
| What runs there | All coding, unit tests, small local runs, building the wheel | `pip install` the wheel, then the benchmarks and the API |
| Disk the project needs | about 0.8 GB Python environment (already created) + 1.6 GB weights + under 100 MB datasets | Same |

We use the **CPU only** on both machines. PyTorch has no backend for the board's Adreno GPU or Hexagon NPU, so those are listed as future work. Nobody has published CPU tokens/sec for this chip, so the board numbers are a result in their own right. We report the PC as a second device too.

### Prior work to cite
- **XGrammar** (arXiv 2411.15100): over 99% of tokens can be checked from the current grammar position alone, so their masks can be cached.
- **JSONSchemaBench** (arXiv 2501.10868): about 10k real-world schemas and a compliance-rate metric.
- **Guidance / LMQL**: the idea of interleaving prompts with constrained generation; our field-wise strategy is a simple version of it.
- **Outlines** and **llama.cpp grammars**: reference systems for comparison.

### Data
- [`paraloq/json_data_extraction`](https://huggingface.co/datasets/paraloq/json_data_extraction): 484 rows of text + schema + gold JSON (Apache-2.0).
- [JSONSchemaBench](https://github.com/guidance-ai/jsonschemabench): the subset of schemas our decoder supports, used to measure compliance.
- `examples/`: 5 schema + document pairs we write by hand (invoice, job posting, paper metadata, product listing, clinic note), about 30 labelled documents in total. They are short enough for 0.8B and cover every card in the library.

---

## 3. Prompt library (`schemaforge/prompts/`)

The library answers three questions for every part of the JSON being generated: **which field is this, what type of value goes here, and what does a correct value look like?**

### 3.1 Prompt card
```python
@dataclass
class PromptCard:
    path: str                 # "invoice.line_items[].unit_price"
    instruction: str          # what to extract: "Price of one unit of this line item"
    type_hint: str            # what the value looks like: "decimal number, no currency symbol, '.' as decimal point"
    examples: list[Example]   # few-shot: (source snippet -> value), e.g. ("2 x Widget @ $4.50", 4.5)
    null_policy: str          # "Use null if the document does not state it"
    enum_notes: dict | None   # one line explaining each allowed enum value
```

### 3.2 Built-in type library (YAML, in `prompts/library/*.yaml`)
Each type has a hint and 3–5 examples. The library ships with these types:

| Type | Hint | Examples |
|---|---|---|
| `string` | the exact text from the document | `"Acme Corp"` |
| `date` | ISO 8601 `YYYY-MM-DD` | "March 3rd, 2024" → `"2024-03-03"` |
| `date-time` | ISO 8601 with time | |
| `email` | | |
| `uri` | | |
| `phone` | | |
| `person-name` | | |
| `address` | | |
| `money` | number with currency removed | "$1,299.00" → `1299.0` |
| `percentage` | number, 0–100 | |
| `integer-count` | whole number | "a dozen" → `12` |
| `boolean` | yes/no cues mapped to true/false | |
| `enum` | the allowed values, each with its meaning | |
| `string-list` | list of short strings | |
| `id-code` | copy the code exactly | SKU, invoice number |

You can add your own types with `--prompt-lib ./my_cards/` or `schemaforge.prompts.register_type("sku", hint=..., examples=[...])`.

### 3.3 How a card is chosen for each schema node (first match wins, then fields are merged)
1. The schema node itself:
   - standard JSON Schema keywords `description` and `examples`
   - our own optional extension keywords `x-prompt` (instruction), `x-examples` (pairs of source snippet and value) and `x-type` (a library type name)
2. Library card for `x-type`
3. Library card for `format` (`date`, `email`, `uri`, …)
4. Card guessed from the field name (`*_date`, `*email*`, `price|amount|total`, `is_*|has_*`, …)
5. Card for the plain JSON type (`string`, `number`, …)

### 3.4 Templates (Jinja2, in `prompts/templates/`)
- `system.j2`: the extraction task, the null policy, and an instruction to copy values from the document rather than invent them
- `single_pass.j2`: the document, then a **field guide** (one line per field: path, instruction, type hint, one example)
- `field.j2`: the document, then **one field's card** with k few-shot examples, ending in `Value:`

There is a token budget for prompts: CPU prefill dominates time to first token, so the few-shot count *k* and the length of the field guide are capped. The trade-off between k and accuracy is one of the benchmarks.

### 3.5 Tooling
- `schemaforge prompts show --schema s.json` prints the card chosen for every field and where it came from (schema, x-type, format, field name, or type default).
- `schemaforge prompts lint` checks that every card's example values validate against that card's type schema. This runs as a unit test as well.

---

## 4. Generation strategies (`strategies/`)

### `single`: one pass
1. Prompt = system + document + field guide.
2. Constrained decode of the whole object in one go.

This is the fastest strategy, with the fewest prefill tokens.

### `fieldwise`: one field at a time (default for the 0.8B model)
1. Prefill system + document **once**, then store a snapshot of the cache, `S_doc`.
2. Walk the schema in declared key order. For each **leaf field** (a scalar, an enum or a list of scalars):
   1. Restore a copy of `S_doc`.
   2. Prefill `field.j2` (about 50–150 tokens, few-shot included).
   3. Constrained decode **that value only**, using a state machine built from that field's sub-schema.
   4. Stop when the value is complete.
3. A **list of objects** is decoded as one chunk, using its sub-schema and a card that lists its item fields.
4. The **assembler** writes each value into the JSON skeleton.

The output is valid by construction, and the validator runs on it anyway.

**Why this suits a 0.8B model:**
- Each step is a small, focused question with its own examples.
- It never has to keep track of a large schema.
- Because the hybrid cache is small, restarting from `S_doc` is cheap, so the document is processed only once rather than once per field.

### `fieldwise --repair` (if time allows)
Run `single` first, then re-ask field-wise only for the fields that fail validation or don't appear in the source.

The benchmarks compare `single` and `fieldwise`, and few-shot k ∈ {0, 1, 3}.

---

## 5. Core engine

### 5.1 Package layout
```
pyproject.toml   # torch (CPU), transformers>=5.8,<6, tokenizers, huggingface_hub, jsonschema, jinja2,
                 # pyyaml, fastapi, uvicorn, typer, datasets, psutil; [dev]: pytest, hypothesis, httpx, build
src/schemaforge/
  model.py           # load Qwen3_5ForCausalLM (fp32|bf16), optional int8 dynamic quant, threads
  engine.py          # prefill/decode loop, sampling, stop rules, per-request metrics
  cache.py           # snapshot/restore (deepcopy), cache size accounting, LRU prefix store
  sparse_head.py     # compute scores only for allowed tokens when there are few
  prompts/           # cards.py, library/*.yaml, templates/*.j2, resolve.py, render.py
  strategies/        # single.py, fieldwise.py, assemble.py
  constrain/
    schema_ir.py     # JSON Schema -> node graph; sub-schema extraction for fieldwise
    json_fsm.py      # byte-level incremental acceptor: clone(), advance(), forced_bytes(), allowed_classes()
    vocab.py         # token -> bytes, byte trie, token-class masks (saved to disk)
    masker.py        # mask cache, trie walk, argmax-first
    forced.py        # jump-forward
  validate.py        # parse + jsonschema + check that values appear in the source
  api.py, cli.py
  bench/             # datasets.py, metrics.py, runner.py, report.py
examples/            # 5 schema + document sets, ~30 labelled documents
tests/
scripts/build_wheel.ps1, scripts/board_setup.sh, scripts/bench_board.sh
```

### 5.2 Generation loop (`engine.py`)
1. Prefill: `out = model.model(input_ids, past_key_values=cache, use_cache=True)`. We call the model's body and take its hidden states, so the output layer runs in our own code.
2. Decode: take the last hidden state, then:
   - the masker returns the allowed set
   - `sparse_head` or the full output layer computes the logits
   - choose a token (greedy by default)
   - advance the state machine
3. If the state machine reports forced bytes, encode them into tokens and feed them in **one** forward pass (jump-forward).
4. Stop when the state machine reaches an accepting state.
5. Metrics recorded per request: time to first token, prefill and decode tok/s, forward-pass count, share of tokens from jump-forward, time spent on masks, peak RSS and cache size.

### 5.3 Supported schema subset
- **Enforced while decoding:**
  - all seven JSON types, plus type lists
  - `properties` and `required` (keys in declared order, optional keys may be skipped, no extra keys)
  - `enum` and `const`
  - `anyOf`/`oneOf` over simple types
  - `items`, `minItems`/`maxItems`
  - `minLength`/`maxLength`
  - non-recursive `$ref`/`$defs`
  - output is compact, with no whitespace
- **Checked only after generation:** `pattern`, `minimum`/`maximum`, `format`. The report counts these separately.
- **Not supported:** recursive schemas, `patternProperties`, `if`/`then`. These raise a clear error and count as "unsupported" in benchmarks.

### 5.4 JSON state machine (`json_fsm.py`)
- An explicit stack of schema frames plus a lexical state. It works on **bytes**, because a byte-level BPE token can split a UTF-8 character.
- `clone()` and `advance(bytes)` are cheap.
- `forced_bytes()` returns text that has only one possible continuation, such as `{"first_key":`, `,"next_key":`, the rest of an enum value once its prefix is unique, and closing brackets.
- `allowed_classes()` reports which token classes are allowed in the current state (string body, number, …), which lets the masker use a precomputed mask.

### 5.5 Token masking (`vocab.py`, `masker.py`)
- **Precomputed once per tokenizer and saved:**
  - the bytes of each token
  - a byte trie over the vocabulary
  - token-class masks: `STRING_SAFE`, `STRING_CLOSE`, `NUMBER_CHARS`, whitespace and punctuation
- **Mask cache** keyed by `(schema node id, lexical state, length bucket)`. This is a simplified version of XGrammar's adaptive mask cache.
- **Fallback:** walk the trie with a cloned state machine, pruning at the first rejected byte. Results are cached.
- **Argmax-first** (greedy decoding): check the unmasked argmax token first, and build the full mask only if it is rejected.

### 5.6 CPU optimizations, each measured on its own
| Optimization | What it does |
|---|---|
| **Score only the allowed tokens** | When few tokens are allowed (enum values, booleans, digits, keys), compute scores only for those rows: `h @ W_out[allowed].T` instead of all 248k. Saves up to about a third of the work for that step |
| Jump-forward | Feed forced text in one forward pass instead of one decode step per token |
| Document snapshot reuse | Field-wise: process the document once and restart from the snapshot for every field |
| Prefix cache across requests | Store a snapshot after `system + schema` for single-pass mode |
| dtype | fp32 vs bf16. Neither CPU is likely to have fast bf16, so measure and keep the faster |
| int8 weights | `torch.ao.quantization.quantize_dynamic` on `nn.Linear`: change in speed and F1 |
| Threads | `torch.set_num_threads` sweep, pinned to the big cores on the board with `taskset` |

---

## 6. Evaluation (`schemaforge bench`)

### Benchmark runs
| Run | Variants |
|---|---|
| Decoding | unconstrained (prompt only) vs constrained |
| Strategy | `single` vs `fieldwise` |
| Prompt library | no cards vs type hints only vs hints + k-shot examples, k ∈ {0, 1, 3} |
| Speed ablations | each item in §5.6 on and off |
| Device | PC (x86) vs IQ-9075 (aarch64) |

### Metrics
| Metric | How we measure it |
|---|---|
| JSON parse rate, schema-compliance rate | paraloq + JSONSchemaBench subset + `examples/` |
| Field-level precision, recall and F1, **broken down by type** | Strings: normalized exact match. Numbers: within a tolerance. Arrays: set match. The by-type breakdown shows what the prompt library contributes |
| Grounding rate | Share of extracted strings that appear (fuzzy-matched) in the source |
| Time to first token, p50/p95 latency, prefill and decode tok/s | Per request |
| Mask overhead | ms per token; mask-cache and argmax-first hit rates |
| Gain from scoring only allowed tokens | Share of steps that used it; ms saved per step |
| Jump-forward gain | Share of output tokens produced without a decode step |
| Memory | Peak RSS; cache size; cost of copying a snapshot |
| Baseline | HF `model.generate()`, unconstrained, same machine and prompts |

`report.py` writes `results/<device>.md` along with plots.

### Resume bullets to fill in from measured results
- Built a prompt-guided, schema-constrained JSON generation library for Qwen3.5-0.8B running on the CPU of a Qualcomm IQ-9075. It includes a type prompt library (**T types**, few-shot) and a byte-level constrained decoder over a 248k-token vocabulary.
- Raised schema compliance from **X%** to **100%**. Field-wise prompting with few-shot type cards raised field F1 from **A** to **B** over single-pass prompting.
- Jump-forward and scoring only the allowed tokens cut decode work by **Z%**, a **W×** speedup. Reusing the document's snapshot saved **M%** of prefill time across fields.
- **P** tok/s decode and **L** ms p50 latency per document on the IQ-9075 CPU; mask overhead under **K ms per token**.

---

## 7. Build order (all on the PC)
1. **Skeleton:** `pyproject`, `model.py`, an unconstrained greedy loop in `engine.py`.
2. **Cache tests:**
   - full prefill equals incremental decode
   - a multi-token forward into a populated cache equals feeding the same tokens one at a time (guards the #45513 path)
   - restoring a snapshot gives identical continuations
3. **Constrained decoder:**
   - `schema_ir`
   - `json_fsm` (unit tests plus Hypothesis property tests)
   - `vocab`
   - `masker`
4. **Prompt library:**
   - `PromptCard`
   - the YAML type library
   - `resolve.py`
   - templates
   - `prompts show` / `prompts lint`
5. **Strategies:** `single`, then `fieldwise` with the assembler, running end to end on `examples/`.
6. **Speed:**
   - mask classes, mask cache and argmax-first
   - `sparse_head`
   - jump-forward
   - snapshot and prefix reuse

   Each sits behind a flag so the ablations can turn it off.
7. **Interfaces:** CLI and FastAPI.
8. **Benchmarks:** loaders, metrics, report. Run the smoke suite on the PC.
9. **Board packaging:**
   - `build_wheel.ps1`: builds a `py3-none-any` wheel
   - `board_setup.sh`: venv, CPU torch wheel for aarch64, install the wheel, download the model, set the CPU governor to `performance`
   - `bench_board.sh`: thread, dtype and int8 sweeps, then the full benchmark
   - README with an architecture diagram, results from both devices, limitations and future work: NPU via QNN or ExecuTorch, GPU via OpenCL, larger models (2B and 4B share the architecture)

---

## 8. Verification
- **PC, `pytest`:**
  - state machine and schema IR
  - masker: every allowed token keeps the state machine alive, and a chosen token is never rejected
  - `sparse_head` matches the full output layer on the allowed set
  - prompt library: lint, and how a card is chosen
  - the cache tests from step 2
  - the assembler
- **PC, extraction:** `schemaforge extract --strategy fieldwise --schema examples/invoice.schema.json --doc examples/invoice/001.txt` returns JSON that passes `jsonschema`.
- **PC, prompts:** `schemaforge prompts show` lists a card, and where it came from, for every field.
- **PC, smoke benchmark:** the constrained run reaches 100% parse and compliance; the unconstrained run comes out lower. `fieldwise` ≥ `single` on F1 on `examples/` is the expected direction, not a pass criterion.
- **Board:** `pip install` the wheel, then run `bash scripts/bench_board.sh`. It produces `results/iq9075.md`. Check that the API responds there with `curl`.

---

## 9. Risks
| Risk | How we handle it |
|---|---|
| 0.8B accuracy is low on long or complex paraloq items | Report relative gains (compliance, field-wise vs single, k-shot). Cap document length. Keep `examples/` as the main accuracy set |
| Field-wise mode costs one field-prompt prefill per field | Keep cards short and few-shot k small; snapshot reuse; report the speed vs accuracy trade-off |
| Jump-forward retokenization lowers accuracy | Structural text only; A/B test it |
| Few-shot examples bias the model toward their values | Examples use different values from the domain; check grounding rate |
| PC (x86, Windows) and board (aarch64, Linux) behave differently | Pure-Python wheel; vocab masks are rebuilt or loaded on each device; the same test suite runs on both |
| A future transformers version changes the cache API | Pin a tested version range; the cache tests catch regressions |
