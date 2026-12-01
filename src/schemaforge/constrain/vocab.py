"""Token -> bytes table, sorted-byte trie, and token-class masks (saved to disk per tokenizer)."""
from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("SCHEMAFORGE_CACHE", Path.home() / ".cache" / "schemaforge"))
VOCAB_FORMAT = 4


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _utf8_shape(tb: bytes) -> tuple[bool, int]:
    """(starts a well-formed UTF-8 run, possibly ending mid-character; number of chars it starts)."""
    pend = 0
    lo, hi = 0x80, 0xBF
    chars = 0
    for b in tb:
        if pend:
            if lo <= b <= hi:
                pend -= 1
                lo, hi = 0x80, 0xBF
                continue
            return False, 0
        if b < 0x80:
            chars += 1
        elif 0xC2 <= b <= 0xDF:
            pend, chars = 1, chars + 1
        elif 0xE0 <= b <= 0xEF:
            pend, chars = 2, chars + 1
            lo, hi = {0xE0: (0xA0, 0xBF), 0xED: (0x80, 0x9F)}.get(b, (0x80, 0xBF))
        elif 0xF0 <= b <= 0xF4:
            pend, chars = 3, chars + 1
            lo, hi = {0xF0: (0x90, 0xBF), 0xF4: (0x80, 0x8F)}.get(b, (0x80, 0xBF))
        else:
            return False, 0
    return True, chars


@dataclass
class Vocab:
    size: int  # rows of the output layer (may exceed the tokenizer's length)
    token_bytes: list  # bytes or None (special / unused ids)
    eos_ids: list[int]
    sorted_bytes: list[bytes] = field(repr=False)
    sorted_ids: list[int] = field(repr=False)
    # string-body class: safe bytes only, well-formed UTF-8 start (sorted by char count)
    str_safe_ids: np.ndarray = field(repr=False)
    str_safe_chars: np.ndarray = field(repr=False)
    # tokens containing '"', '\\' or control bytes (need a state-machine check in strings)
    str_special_ids: np.ndarray = field(repr=False)
    # tokens starting with a UTF-8 continuation byte
    cont_ids: np.ndarray = field(repr=False)
    max_token_chars: int = 0
    digit_ids: dict = field(default_factory=dict, repr=False)

    @property
    def n_normal(self) -> int:
        return len(self.sorted_ids)


def build_vocab(tokenizer, size: int | None = None) -> Vocab:
    b2u = _bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}
    vocab = tokenizer.get_vocab()
    n = max(vocab.values()) + 1
    size = max(size or 0, n)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    try:
        special |= set(tokenizer.added_tokens_decoder.keys())
    except Exception:
        pass
    token_bytes: list = [None] * size
    for s, i in vocab.items():
        if i in special:
            continue
        try:
            token_bytes[i] = bytes(u2b[c] for c in s)
        except KeyError:
            token_bytes[i] = s.encode("utf-8")  # not byte-level; best effort
    normal = [(tb, i) for i, tb in enumerate(token_bytes) if tb]
    normal.sort()
    sorted_bytes = [tb for tb, _ in normal]
    sorted_ids = [i for _, i in normal]

    safe, safe_chars, spec, cont = [], [], [], []
    max_chars = 0
    for tb, i in normal:
        if 0x80 <= tb[0] <= 0xBF:
            cont.append(i)
            continue
        if any(b == 0x22 or b == 0x5C or b < 0x20 for b in tb):
            spec.append(i)
            continue
        ok, chars = _utf8_shape(tb)
        if ok:
            safe.append(i)
            safe_chars.append(chars)
            max_chars = max(max_chars, chars)
    order = np.argsort(np.array(safe_chars, dtype=np.int32), kind="stable")
    eos = []
    for name in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(name)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
            eos.append(tid)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos:
        eos.append(tokenizer.eos_token_id)
    return Vocab(
        size=size,
        token_bytes=token_bytes,
        eos_ids=eos,
        sorted_bytes=sorted_bytes,
        sorted_ids=sorted_ids,
        str_safe_ids=np.array(safe, dtype=np.int64)[order],
        str_safe_chars=np.array(safe_chars, dtype=np.int32)[order],
        str_special_ids=np.array(spec, dtype=np.int64),
        cont_ids=np.array(cont, dtype=np.int64),
        max_token_chars=max_chars,
    )


def _fingerprint(tokenizer, size) -> str:
    v = tokenizer.get_vocab()
    h = hashlib.sha256()
    h.update(f"{VOCAB_FORMAT}|{size}|{len(v)}|{getattr(tokenizer, 'name_or_path', '')}".encode())
    for tok, i in sorted(v.items(), key=lambda x: x[1])[:: max(1, len(v) // 2000)]:
        h.update(f"{i}:{tok}".encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def load_or_build_vocab(tokenizer, size: int | None = None, cache_dir: Path | None = None) -> Vocab:
    cache_dir = Path(cache_dir or CACHE_DIR)
    path = cache_dir / f"vocab-{_fingerprint(tokenizer, size)}.pkl"
    if path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    v = build_vocab(tokenizer, size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(v, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return v
