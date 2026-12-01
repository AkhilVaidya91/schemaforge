"""High-level API: SchemaForge(...).extract(document, schema)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constrain.schema_ir import deref_all
from .engine import Engine, EngineOptions, Metrics
from .model import DEFAULT_MODEL, load_model
from .prompts.cards import library_with
from .prompts.render import PromptOptions
from .prompts.resolve import resolve_fields
from .strategies import run_fieldwise, run_single
from .validate import validate

PLAIN_STRING_TYPES = {"string", "person-name", "address", "id-code", "string-list", "email", "uri", "phone"}


@dataclass
class ExtractResult:
    data: Any
    text: str
    parsed: bool
    compliant: bool
    fully_valid: bool
    errors: list[str]
    post_errors: list[str]
    metrics: dict
    fields: list[dict] = field(default_factory=list)
    grounding_rate: float | None = None
    strategy: str = "fieldwise"

    def to_dict(self):
        return self.__dict__.copy()


def load_json(p) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def collect_strings(data, schema_fields_types: dict[str, str], prefix="") -> list[str]:
    """Extracted strings whose card type means they should be copied from the source."""
    out = []

    def walk(v, path):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, f"{path}.{k}" if path else k)
        elif isinstance(v, list):
            for x in v:
                walk(x, path + "[]")
        elif isinstance(v, str):
            t = schema_fields_types.get(path) or schema_fields_types.get(path + "[]")
            if t in PLAIN_STRING_TYPES:
                out.append(v)

    walk(data, prefix)
    return out


class SchemaForge:
    def __init__(self, model_id: str = DEFAULT_MODEL, dtype: str = "fp32", int8: bool = False, threads: int | None = None,
                 engine_options: EngineOptions | None = None, prompt_lib: str | None = None, lm=None):
        self.lm = lm or load_model(model_id, dtype=dtype, int8=int8, threads=threads)
        self.engine = Engine(self.lm, engine_options)
        self.lib = library_with(prompt_lib)

    def fields(self, schema: dict):
        return resolve_fields(deref_all(schema), self.lib)

    def extract(self, document: str, schema: dict, strategy: str = "fieldwise", prompt: PromptOptions | None = None,
                constrained: bool = True, max_new_tokens: int = 768) -> ExtractResult:
        prompt = prompt or PromptOptions()
        flds = self.fields(schema)
        m = Metrics()
        if strategy == "single":
            data, text, parsed, m, per = run_single(self.engine, schema, document, flds, prompt, constrained, max_new_tokens, m)
        elif strategy == "fieldwise":
            if not constrained:
                raise ValueError("fieldwise strategy is always constrained")
            data, text, parsed, m, per = run_fieldwise(self.engine, schema, document, flds, prompt, m)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        types = {}
        for rf in flds:
            types[rf.card.path] = rf.card.type_name
            for c in rf.item_cards or []:
                types[c.path] = c.type_name
        rep = validate(data, schema, parsed, source=document, ground_strings=collect_strings(data, types) if parsed else None)
        return ExtractResult(data=data, text=text, parsed=parsed, compliant=rep.compliant, fully_valid=rep.fully_valid,
                             errors=rep.errors, post_errors=rep.post_errors, metrics=m.to_dict(), fields=per,
                             grounding_rate=rep.grounding_rate, strategy=strategy)
