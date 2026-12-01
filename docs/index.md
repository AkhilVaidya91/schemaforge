# schemaforge

**A CPU inference engine for structured output generation.**

schemaforge serves Qwen3.5-0.8B so that every response is valid JSON that follows a given JSON
Schema. The guarantee comes from token-level constrained decoding, not from prompting or retries.
It runs on the CPU with its own generation loop on top of PyTorch and `transformers`, and you can
use it as a Python library, a CLI or a REST service.

```{toctree}
:maxdepth: 2
:caption: Guide

getting-started
architecture
constrained-decoding
inference-engine
strategies
prompt-library
cli
rest-api
benchmarks
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```
