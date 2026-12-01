# schemaforge benchmark results: `pc-smoke`

Suite `smoke`, started 2026-11-30 19:41:58. Platform: Windows-11-10.0.26200-SP0 (AMD64), AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD. torch 2.11.0+cpu, transformers 5.24.1, 6 torch threads. Model: Qwen3.5-0.8B, fp32 weights unless noted, CPU only, greedy decoding.

## Headline

| Run | Docs | Parse | Schema compliance | Field F1 | Grounding | p50 latency (s) | p95 latency (s) | TTFT p50 (s) |
|---|---|---|---|---|---|---|---|---|
| `ex_single_free` | 5 | 100.0% | 80.0% | 0.92 | 98.2% | 39.0 | 51.3 | 7.0 |
| `ex_single` | 5 | 100.0% | 100.0% | 0.87 | 97.5% | 37.7 | 42.6 | 8.2 |
| `ex_fieldwise` | 5 | 100.0% | 100.0% | 0.87 | 97.5% | 35.2 | 49.5 | 2.7 |
| `jsb_free` | 4 | 100.0% | 75.0% | – | – | 20.1 | 26.2 | 1.6 |
| `jsb_constrained` | 4 | 100.0% | 100.0% | – | – | 12.7 | 18.2 | 1.4 |

`ex_*` = the 30 hand-labelled documents in `examples/`; `pq_*` = paraloq/json_data_extraction rows; `jsb_*` = JSONSchemaBench schemas (generation from the schema alone, no gold values). `_free` = same prompt, unconstrained decoding (our loop); `ex_hf_generate` = HF `model.generate()` baseline on 10 of the documents. Schema compliance counts the keywords the decoder enforces; pattern/min/max/format are post-checked and reported below.

![compliance](plots/pc-smoke/compliance.png)

### Post-checked keywords (not enforced while decoding)

| Run | Fully valid incl. pattern / min / max / format |
|---|---|
| `ex_single` | 100.0% |
| `ex_fieldwise` | 100.0% |
| `jsb_constrained` | 100.0% |

## Accuracy: strategy and prompt library

Field-level micro F1 on the same ? documents (3 per schema). The single-pass field guide carries at most one example per field, so k=3 applies to field-wise only.

| Prompt | single F1 | fieldwise F1 | single P / R | fieldwise P / R |
|---|---|---|---|---|
| hints + 1-shot (k=1) | 0.87 | 0.87 | 0.94 / 0.80 | 0.89 / 0.86 |

![f1 by prompt](plots/pc-smoke/f1_prompt.png)

On all 30 documents (k=1): single F1 **0.87**, fieldwise F1 **0.87**.

### F1 by field type (all 30 documents, k=1)

| Type | gold values | single F1 | fieldwise F1 |
|---|---|---|---|
| string | 17 | 0.85 | 0.82 |
| string-list | 11 | 0.43 | 1.00 |
| money | 7 | 0.92 | 1.00 |
| integer-count | 6 | 1.00 | 1.00 |
| date | 5 | 1.00 | 0.80 |
| enum | 5 | 1.00 | 1.00 |
| boolean | 5 | 0.80 | 1.00 |
| id-code | 3 | 1.00 | 1.00 |
| person-name | 3 | 0.50 | 0.67 |
| email | 3 | 1.00 | 0.40 |
| phone | 2 | 1.00 | 0.67 |
| uri | 2 | 0.80 | 1.00 |
| integer | 2 | 1.00 | 1.00 |
| percentage | 2 | 1.00 | 0.00 |
| address | 1 | 1.00 | 1.00 |
| number | 1 | 1.00 | 0.00 |
| date-time | 1 | 1.00 | 1.00 |

![f1 by type](plots/pc-smoke/f1_by_type.png)

## Speed

| Run | prefill tok/s | decode tok/s (output tokens / decode time) | decode step (ms) | forward passes / doc | jump-forward share | mask ms / token | argmax-first hit | mask-cache hit | sparse-head steps | peak RSS (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `ex_single` | 113.5 | 5.41 | 206 | 113.2 | 25.5% | 2.179 | 100.0% | 4.7% | 26.7% | 3834 |
| `ex_fieldwise` | 78.3 | 5.44 | 208 | 94.4 | 10.5% | 1.722 | 100.0% | 5.5% | 23.2% | 3834 |
| `ex_single_free` | 128.6 | 5.30 | 189 | 141.8 | 0.0% | 0.000 | – | – | 0.0% | 3836 |
| `jsb_constrained` | 103.3 | 5.96 | 193 | 40.8 | 24.2% | 2.177 | 98.5% | 0.0% | 9.7% | 3883 |
### Speed ablations (each optimization turned off on its own)
