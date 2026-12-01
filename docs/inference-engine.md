# Inference engine

`schemaforge.engine.Engine` is our own generation loop. It calls the model body
(`model.model(input_ids, cache=...)`), takes the last hidden state, and runs the output layer itself.

## Decode step

1. If jump-forward is on and the state machine reports forced bytes, tokenize them and feed them in
   **one** forward pass. With **token healing** (on by default), the last forced token is left to
   the model when a longer vocabulary token starts with it. Forced `{"skills":[` tokenizes as
   `{"` `skills` `":[`, but Qwen writes a list of strings as `":["`, and after a bare `":[` its
   likeliest next token is `]`. Healing feeds `{"` `skills` and lets the masked decoder pick `":["`.
   Healing applies only when the forced text ends by opening a list or object. Re-opening a bare
   `"` between list items would let the model emit `"]` (meant as "close the list"), which there
   starts a new string item `"]"`.
2. Otherwise, look up the allowed set in the mask cache, or compute it if the state is a small
   structural one.
3. If at most `sparse_max` tokens are allowed, score only those rows (`W[allowed] @ h`) instead of
   the full 248,320 × 1024 product.
4. Otherwise, compute dense scores, check the argmax token first, and fall back to the full mask
   only if it is rejected.
5. Advance the state machine and stop when the JSON is complete. No forward pass is spent after the
   last token.

## Options

Every optimization sits behind an `EngineOptions` flag, so the benchmarks can turn each one off:

| Flag | Default | Effect |
|---|---|---|
| `jump_forward` | on | Feed forced text in one forward pass |
| `sparse_head` | on | Score only the allowed rows when at most `sparse_max` (4096) are allowed |
| `argmax_first` | on | Build the mask only when the greedy token is rejected |
| `mask_cache` | on | Reuse masks across steps and requests, keyed by abstract state |
| `snapshot_reuse` | on | Field-wise: restart each field from the document snapshot |
| `prefix_cache` | on | Reuse the system + schema prefix across requests |

## Metrics

Every request records the following in `Metrics.to_dict()`:

* time to first token
* prefill and decode tokens/s
* forward-pass counts
* the share of tokens produced by jump-forward
* mask time per token
* argmax-first and mask-cache hit rates
* the share of steps that used sparse scoring
* snapshot copy cost, cache size and peak RSS

## Model options

`load_model(dtype="fp32"|"bf16", int8=False, threads=None)`. The `int8` option applies
`torch.ao.quantization.quantize_dynamic` to the `nn.Linear` layers of the transformer body. The
tied output layer stays fp32, so sparse scoring can index its rows.
