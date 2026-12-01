# Constrained decoding

## Schema → node graph

`schemaforge.constrain.schema_ir.compile_schema` turns a JSON Schema into a small node graph:
strings (with length bounds), numbers, literal sets (`enum`, `const`, booleans and `null`),
objects (keys in declared order, with required flags), arrays (an item node with min/max items),
and unions resolved by the first byte of the value.

| Category | Keywords |
|---|---|
| Enforced while decoding | all JSON types and type lists, `properties`, `required`, `enum`, `const`, `anyOf`/`oneOf` over simple types, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, non-recursive `$ref`/`$defs`, `allOf` merging |
| Checked after generation | `pattern`, `minimum`, `maximum`, `format`, `multipleOf`, `uniqueItems` |
| Rejected with `UnsupportedSchemaError` | recursive schemas, `patternProperties`, `if`/`then`/`else`, `not`, tuple `items`/`prefixItems` |

## Byte-level state machine

`schemaforge.constrain.json_fsm` works on **bytes**, because a byte-level BPE token can split a
UTF-8 character. A state is an immutable tuple of frames (a stack), so cloning is free, and
`step(state, byte)` returns either a new state or `None`. UTF-8 is validated strictly, including
overlong and surrogate ranges.

* `forced_bytes(state)` returns text with exactly one continuation, such as `{"first_key":"`,
  `,"next_key":`, the rest of a unique enum value, or closing brackets.
* `can_stop(state)` is true when a top-level scalar may end here, so end-of-text is allowed.
* `shortest_completion(state)` closes the JSON when the token budget runs out, so the output always
  parses.

## Token masks

`schemaforge.constrain.vocab` precomputes the following once per tokenizer: the bytes of every
token, a sorted byte list that works as a trie, and three token classes.

* **String-safe tokens** contain no quote, backslash or control byte, and start a well-formed UTF-8
  sequence. They are sorted by character count, so a `maxLength` limit is a prefix slice.
* **String-special tokens** contain quotes, backslashes or control bytes. They are checked one by
  one against the state machine.
* **Continuation tokens** start in the middle of a character.

`schemaforge.constrain.masker.Masker` chooses a path based on the state:

1. Inside a string body, it takes the string-safe class and checks the few thousand special tokens.
2. Anywhere else, it walks the sorted vocabulary and prunes at the first rejected byte.
3. Results are cached by abstract state, with string contents dropped and lengths bucketed. This is
   a simplified version of XGrammar's adaptive mask cache.

During greedy decoding, the engine first checks whether the unmasked argmax token is allowed
(**argmax-first**). It builds the full mask only when that token is rejected.
