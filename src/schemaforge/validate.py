"""Parse + jsonschema validation + check that extracted strings appear in the source."""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import jsonschema

# keywords the decoder does not enforce while generating (counted separately)
POST_ONLY = {"pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
             "format", "uniqueItems", "minProperties", "maxProperties"}


@dataclass
class Report:
    parsed: bool
    compliant: bool  # no violations of keywords the decoder enforces
    fully_valid: bool  # also passes post-checked keywords (pattern, min/max, format, ...)
    errors: list[str] = field(default_factory=list)
    post_errors: list[str] = field(default_factory=list)
    grounded: int = 0
    grounding_total: int = 0

    @property
    def grounding_rate(self):
        return self.grounded / self.grounding_total if self.grounding_total else None


def _validator(schema):
    cls = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
    return cls(schema, format_checker=cls.FORMAT_CHECKER)


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[\s]+", " ", s)
    return s.strip(" .,;:'\"()[]")


def appears_in(value: str, source_norm: str, threshold: float = 0.85) -> bool:
    v = normalize(value)
    if not v:
        return True
    if v in source_norm:
        return True
    n = len(v)
    if n > 400:
        return False
    best = 0.0
    step = 1 if n <= 64 else max(1, n // 4)
    sm = difflib.SequenceMatcher(autojunk=False)
    sm.set_seq2(v)
    for i in range(0, max(1, len(source_norm) - n // 2), step):
        sm.set_seq1(source_norm[i : i + n + n // 5])
        if sm.real_quick_ratio() < threshold:
            continue
        r = sm.ratio()
        if r > best:
            best = r
            if best >= threshold:
                return True
    return best >= threshold


def grounding(strings: list[str], source: str) -> tuple[int, int]:
    src = normalize(source)
    g = sum(1 for s in strings if appears_in(s, src))
    return g, len(strings)


def validate(data: Any, schema: dict, parsed: bool = True, source: str | None = None, ground_strings: list[str] | None = None) -> Report:
    if not parsed:
        return Report(parsed=False, compliant=False, fully_valid=False, errors=["not valid JSON"])
    errs, post = [], []
    try:
        for e in _validator(schema).iter_errors(data):
            msg = f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
            (post if e.validator in POST_ONLY else errs).append(msg[:300])
    except Exception as e:  # malformed schema
        errs.append(f"schema error: {e}"[:300])
    r = Report(parsed=True, compliant=not errs, fully_valid=not errs and not post, errors=errs, post_errors=post)
    if source is not None and ground_strings:
        r.grounded, r.grounding_total = grounding(ground_strings, source)
    return r


def parse(text: str):
    try:
        return json.loads(text), True
    except Exception:
        return None, False
