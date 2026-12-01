# Architecture

```mermaid
flowchart TD
    IN["Request: document + JSON Schema"] --> PL["Prompt library<br/>card per field"]
    IN --> IR["Schema compiler<br/>JSON Schema → node graph"]
    PL --> ST{"Strategy"}
    ST -->|single| P1["Prefill system + schema + document<br/>(prefix cache)"]
    ST -->|fieldwise| P2["Prefill document once → snapshot S_doc<br/>restore S_doc per field"]
    P1 --> LOOP
    P2 --> LOOP
    IR --> FSM["Byte-level JSON state machine"]
    subgraph LOOP["Decode loop"]
        direction TB
        H["Model body → hidden state"] --> M["Masker: allowed tokens"]
        M --> O["Output layer: sparse, or dense + argmax-first"]
        O --> T["Greedy token"]
        T --> J{"Forced text?"}
        J -->|yes| JF["Jump-forward: one forward pass"]
        J -->|no| H
        JF --> H
    end
    FSM <--> M
    LOOP --> AS["Assemble fields → JSON"]
    AS --> V["Validate: jsonschema + grounding"]
```

## Package layout

| Module | Role |
|---|---|
| `schemaforge.model` | Load `Qwen3_5ForCausalLM` (text model only) in fp32 or bf16, optional int8 dynamic quantization, threads |
| `schemaforge.engine` | Prefill/decode loop, token choice, jump-forward, per-request metrics |
| `schemaforge.cache` | Cache snapshot/restore, size accounting, LRU prefix store |
| `schemaforge.sparse_head` | Output layer evaluated on all rows or only the allowed rows |
| `schemaforge.constrain` | Schema IR, JSON state machine, vocabulary tables, masker, jump-forward tokenization |
| `schemaforge.prompts` | Prompt cards, YAML type library, card resolution, Jinja2 templates |
| `schemaforge.strategies` | The `single` and `fieldwise` strategies and JSON assembly |
| `schemaforge.validate` | Parsing, `jsonschema` validation, grounding check |
| `schemaforge.core` | The high-level `SchemaForge.extract()` API |
| `schemaforge.api`, `schemaforge.cli` | REST API (FastAPI) and CLI (Typer) |
| `schemaforge.bench` | Datasets, metrics, benchmark runner, micro-benchmarks, report |

## The model and its cache

Qwen3.5-0.8B is a hybrid of 24 layers: 18 Gated DeltaNet linear-attention layers and 6 gated
full-attention layers. Only the attention layers keep a KV cache that grows with every token
(about 12 KB per token). The DeltaNet layers keep a fixed-size recurrent state. A snapshot of the
whole cache is therefore a few tens of MB and takes milliseconds to copy. This is what makes the
field-wise strategy affordable: the document is processed once, and every field restarts from that
snapshot.
