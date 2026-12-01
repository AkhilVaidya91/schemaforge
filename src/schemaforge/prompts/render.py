"""Render system / single-pass / field prompts through the chat template, with a token budget."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import jinja2

from .cards import PromptCard
from .resolve import NULL_POLICY, ResolvedField

TEMPLATE_DIR = Path(__file__).parent / "templates"
MARKER = "␞SF_SPLIT␞"

_env = jinja2.Environment(
    loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)),
    keep_trailing_newline=True,
    autoescape=False,
    undefined=jinja2.StrictUndefined,
)
_env.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": False}


@dataclass
class PromptOptions:
    mode: str = "cards"  # "cards" (prompt library) | "none" (field path only, no cards)
    k: int = 1  # few-shot examples per field (0 = type hints only)
    guide_budget: int = 700  # max tokens for the single-pass field guide
    field_budget: int = 260  # max tokens for one field prompt
    include_schema: bool = True  # put the compact JSON Schema in the single-pass prompt


def _ntok(tokenizer, text: str) -> int:
    if tokenizer is None:
        return len(text) // 4 + 1
    return len(tokenizer.encode(text, add_special_tokens=False))


def system_text() -> str:
    return _env.get_template("system.j2").render(null_policy="Leave out fields the document does not state, or use null where allowed.").strip()


def chat(tokenizer, user: str, system: str | None = None) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def split_chat(tokenizer, user_with_marker: str, system: str | None = None) -> tuple[str, str]:
    text = chat(tokenizer, user_with_marker, system)
    a, b = text.split(MARKER, 1)
    return a, b


def _strip_schema(s):
    """Compact schema for the prompt: drop our prompt-only extension keywords."""
    if isinstance(s, dict):
        return {k: _strip_schema(v) for k, v in s.items() if not k.startswith("x-") and k not in ("$schema", "$id", "title", "examples")}
    if isinstance(s, list):
        return [_strip_schema(x) for x in s]
    return s


def _ex(v) -> str:
    return json.dumps(v, ensure_ascii=False)


def guide_line(card: PromptCard, k: int, with_example: bool) -> str:
    line = f"{card.path}: {card.instruction}"
    if card.type_hint:
        line += f" ({card.type_hint})"
    if with_example and k > 0:
        exs = [e for e in card.examples if e.source][: min(k, 1)]
        for e in exs:
            line += f'. e.g. "{e.source}" -> {_ex(e.value)}'
    return line


def build_guide(fields: list[ResolvedField], opts: PromptOptions, tokenizer=None) -> list[str]:
    if opts.mode == "none":
        return []
    cards: list[PromptCard] = []
    for rf in fields:
        cards.append(rf.card)
        if rf.item_cards:
            cards.extend(rf.item_cards)
    lines = [guide_line(c, opts.k, True) for c in cards]
    if _ntok(tokenizer, "\n".join(lines)) > opts.guide_budget:
        lines = [guide_line(c, opts.k, False) for c in cards]
    while lines and _ntok(tokenizer, "\n".join(lines)) > opts.guide_budget:
        lines.pop()
    return lines


def single_pass_prompt(tokenizer, schema: dict, document: str, fields: list[ResolvedField], opts: PromptOptions) -> tuple[str, str]:
    """Returns (prefix, rest): prefix = system + schema + guide (reusable across documents)."""
    guide = build_guide(fields, opts, tokenizer)
    schema_json = json.dumps(_strip_schema(schema), ensure_ascii=False, separators=(",", ":")) if opts.include_schema else "(not shown)"
    user = _env.get_template("single_pass.j2").render(schema_json=schema_json, guide=guide, document=document.strip(), marker=MARKER)
    return split_chat(tokenizer, user, system_text())


def field_prompt_text(rf: ResolvedField, opts: PromptOptions, tokenizer=None, card: PromptCard | None = None) -> str:
    card = card or rf.card
    if opts.mode == "none":
        return _env.get_template("field_plain.j2").render(card=card)
    k = opts.k
    item_fields = []
    if rf.item_cards:
        item_fields = [f"{c.path.split('.')[-1]}: {c.instruction} ({c.type_hint})" for c in rf.item_cards]
    while True:
        examples = [e for e in card.examples if e.source is not None][:k]
        text = _env.get_template("field.j2").render(card=card, examples=examples, item_fields=item_fields)
        if k == 0 or _ntok(tokenizer, text) <= opts.field_budget:
            return text
        k -= 1


def fieldwise_prompts(tokenizer, document: str, fields: list[ResolvedField], opts: PromptOptions) -> tuple[str, str, str, list[str]]:
    """Returns (system_prefix, doc_part, suffix_template, field_texts).

    The chat text for field i is: system_prefix + doc_part + field_texts[i] + suffix_template.
    system_prefix is shared across documents (prefix cache); system_prefix+doc_part is the
    document snapshot S_doc.
    """
    doc_block = f'Document:\n"""\n{document.strip()}\n"""\n\n'
    a, suffix = split_chat(tokenizer, MARKER + doc_block + MARKER, system_text())
    # a = system + user header; the doc block sits between the two markers
    doc_part, suffix = suffix.split(MARKER, 1)
    texts = [field_prompt_text(rf, opts, tokenizer) for rf in fields]
    return a, doc_part, suffix, texts


__all__ = ["PromptOptions", "NULL_POLICY", "single_pass_prompt", "fieldwise_prompts", "build_guide", "field_prompt_text", "chat"]
