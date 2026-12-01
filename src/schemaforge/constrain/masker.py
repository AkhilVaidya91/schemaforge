"""Allowed-token sets for a state-machine state: class masks, trie walk, mask cache."""
from __future__ import annotations

import bisect
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch

from . import json_fsm as F
from .vocab import Vocab


@dataclass
class MaskEntry:
    ids: torch.Tensor  # int64 allowed token ids
    _bool: torch.Tensor | None = None
    size: int = 0

    def as_bool(self, vocab_size: int) -> torch.Tensor:
        if self._bool is None:
            m = torch.zeros(vocab_size, dtype=torch.bool)
            m[self.ids] = True
            self._bool = m
        return self._bool


class Masker:
    def __init__(self, vocab: Vocab, use_cache: bool = True, use_classes: bool = True, cache_size: int = 1024):
        self.v = vocab
        self.use_cache = use_cache
        self.use_classes = use_classes
        self.cache: OrderedDict = OrderedDict()
        self.cache_size = cache_size
        self.hits = 0
        self.misses = 0
        F.LEN_BUCKET_MARGIN = max(F.LEN_BUCKET_MARGIN, vocab.max_token_chars + 1)
        self._eos = list(vocab.eos_ids)

    # -- public --------------------------------------------------------------
    def token_ok(self, state, tok: int) -> bool:
        if tok in self._eos:
            return F.can_stop(state) and bool(state)
        tb = self.v.token_bytes[tok] if tok < len(self.v.token_bytes) else None
        if not tb:
            return False
        return F.advance(state, tb) is not None

    def is_small_state(self, state) -> bool:
        """States whose allowed set is found by a cheap trie walk (not a free string body)."""
        if not state:
            return True
        top = state[-1]
        return top[0] != F.STRING

    def lookup(self, state):
        if not self.use_cache:
            return None
        e = self.cache.get(F.state_key(state))
        if e is not None:
            self.cache.move_to_end(F.state_key(state))
            self.hits += 1
        return e

    def allowed(self, state) -> MaskEntry:
        key = F.state_key(state) if self.use_cache else None
        if key is not None:
            e = self.cache.get(key)
            if e is not None:
                self.cache.move_to_end(key)
                self.hits += 1
                return e
        self.misses += 1
        ids = self._compute(state)
        e = MaskEntry(ids=torch.from_numpy(ids), size=len(ids))
        if key is not None:
            self.cache[key] = e
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return e

    # -- computation -----------------------------------------------------------
    def _compute(self, state) -> np.ndarray:
        parts = []
        top = state[-1] if state else None
        if self.use_classes and top is not None and top[0] == F.STRING and top[3] == 0:
            node, n, pend = top[1], top[2], top[4]
            if pend == 0:
                if node.max_len is None or node.max_len - n >= self.v.max_token_chars:
                    parts.append(self.v.str_safe_ids)
                else:
                    rem = node.max_len - n
                    k = int(np.searchsorted(self.v.str_safe_chars, rem, side="right"))
                    parts.append(self.v.str_safe_ids[:k])
                parts.append(self._simulate(state, self.v.str_special_ids))
            else:
                parts.append(self._simulate(state, self.v.cont_ids))
        else:
            parts.append(np.array(self._trie_walk(state), dtype=np.int64))
        if F.can_stop(state) and state:
            parts.append(np.array(self._eos, dtype=np.int64))
        ids = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        return ids

    def _simulate(self, state, cand: np.ndarray) -> np.ndarray:
        tb = self.v.token_bytes
        adv = F.advance
        out = [i for i in cand.tolist() if adv(state, tb[i]) is not None]
        return np.array(out, dtype=np.int64)

    def _trie_walk(self, state) -> list[int]:
        sb, sid = self.v.sorted_bytes, self.v.sorted_ids
        step = F.step
        res: list[int] = []
        stack = [(0, len(sb), 0, state)]
        bl = bisect.bisect_left
        while stack:
            lo, hi, d, st = stack.pop()
            i = lo
            while i < hi and len(sb[i]) == d:
                res.append(sid[i])
                i += 1
            if not st:  # JSON finished: nothing may follow inside this token
                continue
            while i < hi:
                tok = sb[i]
                b = tok[d]
                j = hi if b == 255 else bl(sb, tok[:d] + bytes((b + 1,)), i, hi)
                ns = step(st, b)
                if ns is not None:
                    stack.append((i, j, d + 1, ns))
                i = j
        return res
