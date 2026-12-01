import random

import numpy as np
import torch

from schemaforge.constrain import json_fsm as F
from schemaforge.constrain.forced import encode_forced, heal
from schemaforge.constrain.masker import Masker
from schemaforge.constrain.schema_ir import compile_schema
from schemaforge.sparse_head import OutputHead

SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string", "maxLength": 40}, "n": {"type": "integer"}, "x": {"type": "number"},
    "s": {"enum": ["paid", "pending", "overdue"]}, "ok": {"type": "boolean"},
    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2}}, "required": ["name", "s"]}

PREFIXES = [b"", b'{"name":"', b'{"name":"Ac', b'{"name":"Acme Corp, ', b'{"name":"\\', b'{"name":"\xc3',
            b'{"name":"Acme","n":', b'{"name":"Acme","n":12', b'{"name":"Acme","x":1.', b'{"name":"Acme","s":"p',
            b'{"name":"Acme","s":"paid","ok":', b'{"name":"Acme","s":"paid","tags":["a"']


def test_vocab_bytes_roundtrip(tokenizer, vocab):
    rng = random.Random(0)
    ids = [i for i, b in enumerate(vocab.token_bytes) if b]
    for i in rng.sample(ids, 2000):
        assert b"".join([vocab.token_bytes[i]]).decode("utf-8", "replace") == tokenizer.decode([i]) or "�" in tokenizer.decode([i])
    text = 'Invoice "INV-7" costs €12.50\n'
    enc = tokenizer.encode(text, add_special_tokens=False)
    assert b"".join(vocab.token_bytes[i] for i in enc) == text.encode()


def test_every_allowed_token_keeps_fsm_alive(vocab):
    root = compile_schema(SCHEMA)
    m = Masker(vocab)
    rng = random.Random(1)
    for p in PREFIXES:
        st = F.advance(((F.VALUE, root),), p)
        assert st is not None, p
        e = m.allowed(st)
        assert e.size > 0
        ids = e.ids.tolist()
        for t in rng.sample(ids, min(400, len(ids))):
            if t in vocab.eos_ids:
                assert F.can_stop(st)
                continue
            assert F.advance(st, vocab.token_bytes[t]) is not None, (p, vocab.token_bytes[t])


def test_class_masks_equal_trie_walk(vocab):
    """The fast string-body path must produce exactly the trie-walk set."""
    root = compile_schema(SCHEMA)
    fast, slow = Masker(vocab, use_cache=False), Masker(vocab, use_cache=False, use_classes=False)
    for p in (b'{"name":"Ac', b'{"name":"\xc3', b'{"name":"' + b"a" * 38):
        st = F.advance(((F.VALUE, root),), p)
        a = set(fast.allowed(st).ids.tolist())
        b = set(slow.allowed(st).ids.tolist())
        assert a == b, (p, len(a), len(b), list(a ^ b)[:5])


def test_rejected_tokens_really_rejected(vocab):
    root = compile_schema(SCHEMA)
    m = Masker(vocab)
    st = F.advance(((F.VALUE, root),), b'{"name":"Acme","s":"p')
    allowed = set(m.allowed(st).ids.tolist())
    rng = random.Random(2)
    others = [i for i in rng.sample(range(len(vocab.token_bytes)), 5000) if i not in allowed and vocab.token_bytes[i]]
    for t in others:
        assert F.advance(st, vocab.token_bytes[t]) is None


def test_mask_cache_hits(vocab):
    root = compile_schema({"type": "object", "properties": {"q": {"type": "string"}}})  # default 300-char cap
    m = Masker(vocab)
    s1 = F.advance(((F.VALUE, root),), b'{"q":"Ac')
    s2 = F.advance(((F.VALUE, root),), b'{"q":"Something else')
    m.allowed(s1)
    assert m.lookup(s2) is not None  # same abstract state (string contents dropped)


def test_forced_encoding(tokenizer, vocab):
    covered, ids = encode_forced(tokenizer, vocab, b',"name":"')
    assert covered == b',"name":"' and ids
    covered, ids = encode_forced(tokenizer, vocab, b'"caf\xc3')  # ends mid-character
    assert covered == b'"caf'


def test_token_healing_drops_extendable_tail(tokenizer, vocab):
    covered, ids = encode_forced(tokenizer, vocab, b'{"skills":[')
    healed, hids = heal(vocab, covered, ids)
    assert healed == b'{"skills' and hids == ids[:-1]  # b'":[' extends to b'":["', so the model chooses it
    # the masked decoder can then emit the merged token from the healed state
    root = compile_schema({"type": "object", "properties": {"skills": {"type": "array", "items": {"type": "string"}}}, "required": ["skills"]})
    state = F.advance(((F.VALUE, root),), healed)
    merged = tokenizer.encode('":["', add_special_tokens=False)
    assert len(merged) == 1 and Masker(vocab).token_ok(state, merged[0])
    # a bare opening quote between list items is not healed (the model could read '"]' as a new item)
    covered, ids = encode_forced(tokenizer, vocab, b'"')
    assert heal(vocab, covered, ids) == (covered, ids)


def test_sparse_head_matches_dense():
    torch.manual_seed(0)
    W = torch.randn(5000, 64)
    head = OutputHead(W)
    h = torch.randn(64)
    ids = torch.tensor([3, 17, 4999, 250, 1])
    dense = head.dense(h)
    assert torch.allclose(head.sparse(h, ids), dense[ids], atol=1e-4)
    assert int(ids[int(torch.argmax(head.sparse(h, ids)))]) == int(ids[int(torch.argmax(dense[ids]))])
