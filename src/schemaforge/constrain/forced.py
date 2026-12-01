"""Jump-forward: turn forced bytes into tokens fed in a single forward pass."""
from __future__ import annotations

from bisect import bisect_right


def utf8_prefix(data: bytes) -> bytes:
    """Longest prefix of `data` that is complete UTF-8 (forced text may end mid-character)."""
    for cut in range(len(data), max(len(data) - 4, 0) - 1, -1):
        try:
            data[:cut].decode("utf-8")
            return data[:cut]
        except UnicodeDecodeError:
            continue
    return b""


def encode_forced(tokenizer, vocab, data: bytes) -> tuple[bytes, list[int]]:
    """Return (bytes actually covered, token ids). Ids decode back to exactly those bytes."""
    data = utf8_prefix(data)
    if not data:
        return b"", []
    ids = tokenizer.encode(data.decode("utf-8"), add_special_tokens=False)
    tb = vocab.token_bytes
    if any(i >= len(tb) or tb[i] is None for i in ids) or b"".join(tb[i] for i in ids) != data:
        return b"", []
    return data, ids


def extendable(vocab, token: bytes) -> bool:
    """True if some vocabulary token is `token` plus more bytes (e.g. b' [' -> b' ["')."""
    sb = vocab.sorted_bytes
    i = bisect_right(sb, token)
    return i < len(sb) and sb[i].startswith(token)


def heal(vocab, covered: bytes, ids: list[int]) -> tuple[bytes, list[int]]:
    """Token healing for jump-forward: drop the last forced token when a longer token starts with it.

    The forced text is tokenized on its own, so its last token may be one the model would never
    produce at that point (Qwen writes ' ["' as one token; a bare ' [' is usually followed by ']').
    Handing that token back to the masked decoder lets the model pick the merged form.

    Only a token that ends by opening a list or object is healed. Re-opening a bare string quote
    lets the model read ``"]`` (meant as "close the list") as a new string starting with ``]``.
    """
    if not ids:
        return covered, ids
    last = vocab.token_bytes[ids[-1]]
    if last.rstrip().endswith((b"[", b"{")) and extendable(vocab, last):
        return covered[: len(covered) - len(last)], ids[:-1]
    return covered, ids
