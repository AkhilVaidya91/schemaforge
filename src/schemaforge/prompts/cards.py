"""Prompt cards and the type library (built-in YAML + user-registered types)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LIBRARY_DIR = Path(__file__).parent / "library"


@dataclass
class Example:
    source: str | None  # snippet of a document (None: value-only example)
    value: Any


@dataclass
class PromptCard:
    path: str  # "invoice.line_items[].unit_price"
    instruction: str  # what to extract
    type_hint: str  # what the value looks like
    examples: list[Example] = field(default_factory=list)  # few-shot (source snippet -> value)
    null_policy: str = ""  # "If the document does not state it, answer null."
    enum_notes: dict | None = None  # allowed enum value -> one-line meaning
    type_name: str = "string"  # library type the card came from
    source: str = ""  # where the card came from (schema / x-type / format / name / type-default)


@dataclass
class TypeEntry:
    name: str
    hint: str
    instruction: str
    examples: list[Example]
    schema: dict = field(default_factory=lambda: {})
    origin: str = "builtin"


class TypeLibrary:
    def __init__(self):
        self.types: dict[str, TypeEntry] = {}

    def load_dir(self, path: str | Path, origin: str = "builtin") -> "TypeLibrary":
        for f in sorted(Path(path).glob("*.yaml")) + sorted(Path(path).glob("*.yml")):
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            for name, spec in data.items():
                self.register(name, origin=f"{origin}:{f.name}", **spec)
        return self

    def register(self, name: str, hint: str, examples=(), instruction: str | None = None, schema: dict | None = None, origin: str = "user") -> TypeEntry:
        exs = []
        for e in examples or ():
            if isinstance(e, Example):
                exs.append(e)
            elif isinstance(e, dict):
                exs.append(Example(source=e.get("source"), value=e.get("value")))
            else:
                src, val = e
                exs.append(Example(source=src, value=val))
        entry = TypeEntry(
            name=name,
            hint=hint,
            instruction=instruction or "The {label}",
            examples=exs,
            schema=schema or {},
            origin=origin,
        )
        self.types[name] = entry
        return entry

    def get(self, name: str) -> TypeEntry | None:
        return self.types.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self.types

    def names(self) -> list[str]:
        return sorted(self.types)


_default: TypeLibrary | None = None


def default_library() -> TypeLibrary:
    global _default
    if _default is None:
        _default = TypeLibrary().load_dir(LIBRARY_DIR)
    return _default


def register_type(name: str, hint: str, examples=(), instruction: str | None = None, schema: dict | None = None) -> TypeEntry:
    """Add a type card to the default library (e.g. register_type("sku", hint=..., examples=[...]))."""
    return default_library().register(name, hint=hint, examples=examples, instruction=instruction, schema=schema)


def library_with(extra_dir: str | Path | None) -> TypeLibrary:
    lib = TypeLibrary()
    lib.types = dict(default_library().types)
    if extra_dir:
        lib.load_dir(extra_dir, origin="user")
    return lib
