# Benchmarks

`schemaforge bench --suite full --device pc` runs the configurations below and writes
`results/<device>.md`, plots and per-item JSONL. If a run is interrupted, rerunning it skips the
items that already finished.

| Group | Runs |
|---|---|
| Decoding | unconstrained (prompt only) vs constrained; HF `model.generate()` baseline |
| Strategy | `single` vs `fieldwise` |
| Prompt library | no cards vs type hints only (k=0) vs hints + k-shot (k=1, 3) |
| Speed ablations | jump-forward, token healing, sparse output layer, argmax-first, mask cache, snapshot reuse and prefix cache, each off on its own, and all off together |
| Model | int8 dynamic quantization; thread sweep; fp32 vs bf16 |
| Data | `examples/` (30 hand-labelled documents), paraloq/json_data_extraction (sample), JSONSchemaBench (sample, plus the share of supported schemas) |

## Metrics

* JSON parse rate and schema-compliance rate, plus a "fully valid" rate that also counts the
  post-checked keywords.
* Field-level precision, recall and F1, overall and broken down by card type. Strings use
  normalized exact match, numbers a tolerance, and lists set match.
* Grounding rate: the share of extracted strings that appear (fuzzy-matched) in the source.
* Latency p50/p95, time to first token, prefill and decode tokens/s, mask overhead, jump-forward
  share, sparse-step share, cache size and peak RSS.

## Results on the development PC

```{include} ../results/pc.md
:heading-offset: 1
:relative-images:
```
