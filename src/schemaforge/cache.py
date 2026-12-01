"""Cache snapshots (deepcopy), size accounting, and an LRU store of prefix snapshots."""
from __future__ import annotations

import copy
import time
from collections import OrderedDict

import torch


def snapshot(cache):
    return copy.deepcopy(cache)


def restore(snap):
    """A fresh, independent copy of a snapshot (the snapshot itself stays untouched)."""
    return copy.deepcopy(snap)


def _walk_bytes(obj, seen) -> int:
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_walk_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_walk_bytes(v, seen) for v in obj)
    if hasattr(obj, "__dict__"):
        return sum(_walk_bytes(v, seen) for v in vars(obj).values())
    return 0


def cache_nbytes(cache) -> int:
    return _walk_bytes(cache, set())


class PrefixStore:
    """LRU map: token-id prefix -> (cache snapshot, last hidden state)."""

    def __init__(self, capacity: int = 8):
        self.capacity = capacity
        self.store: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, ids: list[int]):
        key = tuple(ids)
        item = self.store.get(key)
        if item is None:
            self.misses += 1
            return None
        self.store.move_to_end(key)
        self.hits += 1
        return item

    def put(self, ids: list[int], cache, hidden):
        self.store[tuple(ids)] = (snapshot(cache), hidden.clone())
        if len(self.store) > self.capacity:
            self.store.popitem(last=False)

    def clear(self):
        self.store.clear()


class Timer:
    def __init__(self):
        self.t = 0.0

    def __enter__(self):
        self._s = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.t = time.perf_counter() - self._s
