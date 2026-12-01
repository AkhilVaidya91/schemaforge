# Prompt library

For every part of the JSON being generated, the library answers three questions: which field is
this, what type of value goes here, and what does a correct value look like?

## Prompt cards

```python
@dataclass
class PromptCard:
    path: str            # "line_items[].unit_price"
    instruction: str     # what to extract
    type_hint: str       # what the value looks like
    examples: list       # few-shot (source snippet -> value)
    null_policy: str     # "If the document does not state it, answer null."
    enum_notes: dict     # meaning of each allowed enum value
```

## Built-in types

The library ships 17 types in `schemaforge/prompts/library/*.yaml`: `string`, `number`, `integer`,
`integer-count`, `boolean`, `enum`, `string-list`, `date`, `date-time`, `email`, `uri`, `phone`,
`person-name`, `address`, `money`, `percentage` and `id-code`. Each type has a hint, an instruction
template, 2–4 examples, and a value schema. `schemaforge prompts lint` checks every example against
that schema.

## How a card is chosen

The first match wins for the type card, then the fields are merged:

1. The schema node itself: `description`/`examples`, or the extension keywords `x-prompt`,
   `x-examples`, `x-type` and `x-enum-notes`.
2. The library card for `x-type`.
3. The library card for `format` (`date`, `email`, `uri`, …).
4. A card guessed from the field name (`*_date`, `*email*`, `price|amount|total`, `is_*|has_*`, …).
5. The card for the plain JSON type.

## Adding your own types

```python
from schemaforge import register_type
register_type("sku", hint="product code, copied exactly", examples=[("SKU: AB-12", "AB-12")])
```

You can also pass a directory of YAML files: `schemaforge extract --prompt-lib ./my_cards/ ...`.

## Token budget

CPU prefill dominates time to first token, so prompts are capped. The single-pass field guide is
limited to `guide_budget` tokens and each field prompt to `field_budget` tokens. When a prompt is
over budget, examples are dropped first.
