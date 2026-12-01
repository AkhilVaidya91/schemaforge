# Generation strategies

## `single`: one pass

The prompt is the system message, the compact schema, a field guide and then the document. The
prefix up to the document is stored in the prefix cache, so later documents with the same schema
skip it. The whole object is decoded in one constrained pass. This strategy needs the fewest
prefill tokens.

## `fieldwise`: one field at a time (default)

```mermaid
sequenceDiagram
    participant S as Strategy
    participant E as Engine
    S->>E: prefill system + document
    E-->>S: snapshot S_doc
    loop every leaf field, in declared order
        S->>E: restore a copy of S_doc
        S->>E: prefill the field card (instruction, hint, k examples)
        E-->>S: constrained value (sub-schema state machine)
    end
    S->>S: assemble JSON, validate
```

* Leaf fields are scalars, enums and lists of scalars. A **list of objects** is decoded as one
  chunk, with a card that lists its item fields.
* Optional fields are decoded with `anyOf: [field, null]`. When the model answers `null` for a field
  the schema doesn't allow to be null, the key is left out.
* Each step is a small, focused question with its own examples, which suits a 0.8B model.
