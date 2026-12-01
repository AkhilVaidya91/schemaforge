# schemaforge benchmark results: `pc`

Suite `full`, started 2026-11-30 19:56:19. Platform: Windows-11-10.0.26200-SP0 (AMD64), AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD. torch 2.11.0+cpu, transformers 5.24.1, 6 torch threads. Model: Qwen3.5-0.8B, fp32 weights unless noted, CPU only, greedy decoding.

## Headline

| Run | Docs | Parse | Schema compliance | Field F1 | Grounding | p50 latency (s) | p95 latency (s) | TTFT p50 (s) |
|---|---|---|---|---|---|---|---|---|
| `ex_single_free` | 30 | 93.3% | 73.3% | 0.81 | 92.3% | 35.6 | 47.3 | 1.4 |
| `ex_hf_generate` | 10 | 100.0% | 80.0% | 0.87 | 94.3% | 46.5 | 56.3 | – |
| `ex_single` | 30 | 100.0% | 100.0% | 0.59 | 87.6% | 24.2 | 39.9 | 1.4 |
| `ex_fieldwise` | 30 | 100.0% | 100.0% | 0.80 | 95.1% | 30.0 | 44.1 | 2.0 |
| `pq_single_free` | 10 | 30.0% | 10.0% | 0.16 | 50.0% | 89.0 | 153.8 | 10.1 |
| `pq_single` | 10 | 100.0% | 100.0% | 0.57 | 91.4% | 40.5 | 96.0 | 10.5 |
| `pq_fieldwise` | 10 | 100.0% | 100.0% | 0.71 | 87.3% | 45.0 | 68.5 | 4.1 |
| `jsb_free` | 24 | 91.7% | 62.5% | – | – | 24.0 | 60.9 | 1.4 |
| `jsb_constrained` | 24 | 100.0% | 100.0% | – | – | 8.4 | 17.6 | 1.3 |

`ex_*` = the 30 hand-labelled documents in `examples/`; `pq_*` = paraloq/json_data_extraction rows; `jsb_*` = JSONSchemaBench schemas (generation from the schema alone, no gold values). `_free` = same prompt, unconstrained decoding (our loop); `ex_hf_generate` = HF `model.generate()` baseline on 10 of the documents. Schema compliance counts the keywords the decoder enforces; pattern/min/max/format are post-checked and reported below.

![compliance](plots/pc/compliance.png)

### Post-checked keywords (not enforced while decoding)

| Run | Fully valid incl. pattern / min / max / format |
|---|---|
| `ex_single` | 86.7% |
| `ex_fieldwise` | 100.0% |
| `pq_single` | 70.0% |
| `pq_fieldwise` | 80.0% |
| `jsb_constrained` | 83.3% |

## Accuracy: strategy and prompt library

Field-level micro F1 on the same 15 documents (3 per schema). The single-pass field guide carries at most one example per field, so k=3 applies to field-wise only.

| Prompt | single F1 | fieldwise F1 | single P / R | fieldwise P / R |
|---|---|---|---|---|
| no cards (path only) | 0.67 | 0.41 | 0.78 / 0.60 | 0.41 / 0.41 |
| type hints only (k=0) | 0.38 | 0.72 | 0.27 / 0.65 | 0.75 / 0.68 |
| hints + 1-shot (k=1) | 0.50 | 0.82 | 0.40 / 0.67 | 0.82 / 0.81 |
| hints + 3-shot (k=3) | – | 0.81 | – / – | 0.80 / 0.82 |

![f1 by prompt](plots/pc/f1_prompt.png)

On all 30 documents (k=1): single F1 **0.59**, fieldwise F1 **0.80**.

### F1 by field type (all 30 documents, k=1)

| Type | gold values | single F1 | fieldwise F1 |
|---|---|---|---|
| string | 88 | 0.79 | 0.72 |
| string-list | 60 | 0.09 | 0.98 |
| money | 40 | 0.71 | 0.86 |
| integer-count | 32 | 0.68 | 0.85 |
| enum | 30 | 0.97 | 1.00 |
| date | 26 | 0.86 | 0.76 |
| boolean | 26 | 0.80 | 0.82 |
| person-name | 18 | 0.50 | 0.74 |
| id-code | 16 | 0.67 | 0.73 |
| email | 13 | 0.87 | 0.22 |
| integer | 12 | 0.92 | 0.70 |
| uri | 9 | 0.69 | 1.00 |
| percentage | 9 | 0.76 | 0.25 |
| phone | 6 | 0.67 | 0.40 |
| date-time | 6 | 1.00 | 1.00 |
| number | 5 | 0.91 | 0.57 |
| address | 4 | 0.80 | 0.75 |
| other | 0 | 0.00 | 0.00 |

![f1 by type](plots/pc/f1_by_type.png)

## Speed

| Run | prefill tok/s | decode tok/s (output tokens / decode time) | decode step (ms) | forward passes / doc | jump-forward share | mask ms / token | argmax-first hit | mask-cache hit | sparse-head steps | peak RSS (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `ex_single` | 115.6 | 5.67 | 193 | 123.9 | 21.5% | 1.905 | 99.6% | 5.8% | 25.6% | 3877 |
| `ex_fieldwise` | 92.7 | 6.35 | 181 | 82.4 | 10.7% | 1.560 | 99.9% | 5.8% | 24.8% | 3877 |
| `ex_single_free` | 116.8 | 5.33 | 188 | 134.6 | 0.0% | 0.000 | – | – | 0.0% | 3877 |
| `pq_single` | 127.7 | 6.29 | 193 | 143.5 | 37.0% | 2.454 | 99.9% | 3.4% | 11.8% | 3946 |
| `pq_fieldwise` | 88.6 | 6.08 | 188 | 111.8 | 16.2% | 1.682 | 99.6% | 3.8% | 13.1% | 3946 |
| `jsb_constrained` | 111.6 | 6.43 | 182 | 35.1 | 28.9% | 2.117 | 99.2% | 6.6% | 30.1% | 3951 |
| `int8_single` | 150.8 | 6.10 | 178 | 89.9 | 26.6% | 2.050 | 99.9% | 4.9% | 28.8% | 7055 |
| `int8_fieldwise` | 101.1 | 6.67 | 170 | 90.5 | 11.3% | 1.640 | 100.0% | 3.7% | 21.0% | 7055 |

Baseline on the same 10 documents, unconstrained: HF `generate()` 45.4 s/doc (2.97 output tok/s incl. prefill) vs our loop 37.4 s/doc (3.57 tok/s incl. prefill). Constrained single-pass on all 30 docs: 32.0 s/doc.

### Speed ablations (each optimization turned off on its own)

**fieldwise** (5 documents, 1 per schema)

| Variant | mean s/doc | vs all-on | decode forwards / doc | prefill tokens / doc | mask ms / token | head ms / step | F1 |
|---|---|---|---|---|---|---|---|
| `abl_fw_all_on` | 38.1 | 1.00× | 86.6 | 1194 | 1.748 | 47.2 | 0.87 |
| `abl_fw_no_jump_forward` | 50.8 | 1.33× | 151.4 | 1194 | 1.634 | 42.2 | 0.58 |
| `abl_fw_no_sparse_head` | 38.0 | 1.00× | 86.6 | 1194 | 2.124 | 60.0 | 0.87 |
| `abl_fw_no_argmax_first` | 36.6 | 0.96× | 86.6 | 1194 | 2.910 | 45.9 | 0.87 |
| `abl_fw_no_mask_cache` | 37.2 | 0.98× | 86.6 | 1194 | 1.836 | 47.0 | 0.87 |
| `abl_fw_no_snapshot_reuse` | 50.3 | 1.32× | 86.6 | 2762 | 1.678 | 45.3 | 0.87 |
| `abl_fw_all_off` | 80.0 | 2.10× | 151.4 | 3399 | 9.266 | 62.7 | 0.58 |

![ablation fieldwise](plots/pc/ablation_fieldwise.png)

**single** (10 documents, 2 per schema)

| Variant | mean s/doc | vs all-on | decode forwards / doc | prefill tokens / doc | mask ms / token | head ms / step | F1 |
|---|---|---|---|---|---|---|---|
| `abl_single_all_on` | 31.1 | 1.00× | 86.7 | 544 | 2.136 | 46.1 | 0.79 |
| `abl_single_no_jump_forward` | 37.3 | 1.20× | 133.9 | 544 | 1.459 | 35.2 | 0.87 |
| `abl_single_no_prefix_cache` | 33.5 | 1.08× | 86.7 | 939 | 2.134 | 44.7 | 0.79 |
| `abl_single_all_off` | 43.0 | 1.38× | 133.9 | 939 | 7.811 | 60.3 | 0.87 |

![ablation single](plots/pc/ablation_single.png)

### int8 dynamic quantization (transformer body; output layer stays fp32)

| Strategy | fp32 F1 | int8 F1 | fp32 s/doc | int8 s/doc |
|---|---|---|---|---|
| fieldwise | 0.82 | 0.62 | 31.6 | 31.7 |
| single | 0.50 | 0.71 | 36.8 | 23.2 |

## Micro-benchmarks

| torch threads | prefill tok/s (256-token prompt) | decode step incl. output layer (ms) | decode tok/s |
|---|---|---|---|
| 1 | 40.8 | 241 | 4.16 |
| 2 | 71.5 | 232 | 4.30 |
| 4 | 96.3 | 263 | 3.81 |
| 6 | 118.4 | 245 | 4.09 |
| 8 | 124.8 | 255 | 3.93 |
| 12 | 117.2 | 282 | 3.54 |

![threads decode](plots/pc/threads_decode.png) ![threads prefill](plots/pc/threads_prefill.png)

| Weights | prefill tok/s (128 tokens) | decode step (ms) | decode tok/s |
|---|---|---|---|
| bf16 | 16.8 | 1412 | 0.71 |
| int8 | 124.9 | 221 | 4.52 |
| fp32 | 86.6 | 237 | 4.22 |

Output layer (1024 × 248,320): dense 55.3 ms; scoring only the allowed rows: 2 rows 0.01 ms, 16 rows 0.01 ms, 256 rows 0.09 ms, 4096 rows 3.24 ms, 32768 rows 27.11 ms.

Cache snapshot after a 100-token document: 22.0 MB, deepcopy 7.1 ms.

Cache snapshot after a 400-token document: 29.1 MB, deepcopy 8.1 ms.

| Decoder state | allowed tokens | cold mask (ms) | cached (ms) | trie walk only (ms) |
|---|---|---|---|---|
| structural (object start) | 2 | 0.98 | 0.001 | 0.5 |
| string body | 245,430 | 6.88 | 0.002 | 1174.8 |
| number | 12 | 1.37 | 0.002 | 1.0 |
| enum value | 12 | 1.30 | 0.002 | 1.2 |
| boolean | 8 | 0.99 | 0.002 | 0.9 |

## JSONSchemaBench: share of schemas the decoder supports

| Subset | schemas | supported | rate | most common unsupported reasons |
|---|---|---|---|---|
| Github_easy | 577 | 551 | 95.5% | keyword not supported (14); ambiguous anyOf/oneOf alternatives (11); recursive schema via #/definitions/result (1) |
| Github_medium | 586 | 492 | 84.0% | keyword not supported (52); ambiguous anyOf/oneOf alternatives (34); recursive schema via #/definitions/component (1); recursive schema via #/definitions/outputItem (1) |
| Glaiveai2K | 513 | 491 | 95.7% | ambiguous anyOf/oneOf alternatives (13); keyword not supported (9) |
| Kubernetes | 320 | 314 | 98.1% | recursive schema via #/definitions/https (5); recursive schema via #/definitions/io_k8s_apiextensions-apis (1) |
| Snowplow | 121 | 113 | 93.4% | ambiguous anyOf/oneOf alternatives (5); keyword not supported (3) |
| JsonSchemaStore | 148 | 66 | 44.6% | keyword not supported (51); ambiguous anyOf/oneOf alternatives (26); schema 'false' admits no value (1); recursive schema via #/definitions/configuration (1) |
| WashingtonPost | 38 | 27 | 71.1% | keyword not supported (10); ambiguous anyOf/oneOf alternatives (1) |
| Github_hard | 368 | 238 | 64.7% | keyword not supported (86); ambiguous anyOf/oneOf alternatives (29); recursive schema via # (2); recursive schema via #/definitions/MyGame_Example_Monster (2) |
| **all** | 2671 | 2292 | 85.8% | |

paraloq: 484 rows, 478 with supported schemas, 127 short enough (text ≤ 1,500 chars, schema ≤ 3,000 chars); a fixed random sample of 10 of those was run.
