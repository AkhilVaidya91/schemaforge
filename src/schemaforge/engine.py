"""Our own CPU generation loop on top of transformers, with explicit cache control.

prefill:  model.model(input_ids, cache=...) -> hidden states; the output layer runs here.
decode:   masker -> allowed set -> sparse or dense scores -> greedy token -> advance FSM.
jump-forward: forced bytes are tokenized and fed in a single forward pass; with token healing the
              last forced token is left to the model when a longer token could start there.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import psutil
import torch

from . import cache as C
from .constrain import json_fsm as F
from .constrain.forced import encode_forced, heal
from .constrain.masker import Masker
from .constrain.schema_ir import Node
from .constrain.vocab import load_or_build_vocab
from .model import LoadedModel
from .sparse_head import OutputHead


@dataclass
class EngineOptions:
    jump_forward: bool = True
    token_healing: bool = True  # jump-forward leaves an extendable last token to the model
    sparse_head: bool = True
    sparse_max: int = 4096  # use sparse scoring when at most this many tokens are allowed
    argmax_first: bool = True
    mask_cache: bool = True
    mask_classes: bool = True
    snapshot_reuse: bool = True  # fieldwise: restart every field from the document snapshot
    prefix_cache: bool = True  # reuse system(+schema) prefix across requests


@dataclass
class Metrics:
    t_start: float = field(default_factory=time.perf_counter)
    ttft: float | None = None
    total_time: float = 0.0
    prefill_tokens: int = 0
    prefill_time: float = 0.0
    prefix_hit_tokens: int = 0
    decode_forwards: int = 0  # single-token decode passes
    decode_time: float = 0.0
    forced_forwards: int = 0  # jump-forward passes
    forced_tokens: int = 0
    forced_time: float = 0.0
    gen_tokens: int = 0  # output tokens chosen by the model
    mask_time: float = 0.0
    head_time: float = 0.0
    mask_lookups: int = 0
    mask_cache_hits: int = 0
    mask_computes: int = 0
    argmax_first_tries: int = 0
    argmax_first_hits: int = 0
    sparse_steps: int = 0
    dense_steps: int = 0
    budget_cutoffs: int = 0
    snapshot_copies: int = 0
    snapshot_time: float = 0.0
    cache_bytes: int = 0
    snapshot_bytes: int = 0
    peak_rss_mb: float = 0.0

    @property
    def forward_passes(self) -> int:
        return self.decode_forwards + self.forced_forwards + (1 if self.prefill_tokens else 0)

    def out_tokens(self) -> int:
        return self.gen_tokens + self.forced_tokens

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("t_start", None)
        d["forward_passes"] = self.forward_passes
        d["out_tokens"] = self.out_tokens()
        d["prefill_tok_s"] = self.prefill_tokens / self.prefill_time if self.prefill_time else None
        dec_t = self.decode_time + self.forced_time
        d["decode_tok_s"] = self.out_tokens() / dec_t if dec_t else None
        d["mask_ms_per_token"] = 1000 * self.mask_time / self.gen_tokens if self.gen_tokens else None
        d["forced_share"] = self.forced_tokens / self.out_tokens() if self.out_tokens() else None
        return d


_proc = psutil.Process()


def rss_mb() -> float:
    """Peak resident memory of this process (MB) where the OS reports it, else current RSS."""
    mi = _proc.memory_info()
    peak = getattr(mi, "peak_wset", None)  # Windows
    if peak is None:
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KiB
        except Exception:
            peak = mi.rss
    return max(peak, mi.rss) / 2**20


class Engine:
    def __init__(self, lm: LoadedModel, opts: EngineOptions | None = None):
        self.lm = lm
        self.tok = lm.tokenizer
        self.opts = opts or EngineOptions()
        self.head = OutputHead(lm.head_weight)
        self.vocab = load_or_build_vocab(self.tok, size=self.head.vocab_size)
        self.masker = Masker(self.vocab, use_cache=self.opts.mask_cache, use_classes=self.opts.mask_classes)
        self.prefix_store = C.PrefixStore()
        self.eos = set(self.vocab.eos_ids)

    def set_options(self, opts: EngineOptions):
        self.opts = opts
        self.masker = Masker(self.vocab, use_cache=opts.mask_cache, use_classes=opts.mask_classes)
        self.prefix_store.clear()

    # -- model calls ---------------------------------------------------------------
    def new_cache(self):
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=self.lm.model.config)

    @torch.inference_mode()
    def forward(self, ids: list[int], cache) -> torch.Tensor:
        x = torch.tensor([ids], dtype=torch.long)
        out = self.lm.body(input_ids=x, cache=cache, use_cache=True)
        return out.last_hidden_state[0, -1].float()

    def prefill(self, ids: list[int], cache, m: Metrics) -> torch.Tensor:
        t = time.perf_counter()
        h = self.forward(ids, cache)
        m.prefill_time += time.perf_counter() - t
        m.prefill_tokens += len(ids)
        return h

    def prefill_with_prefix(self, ids: list[int], cache_point: int, m: Metrics):
        """Prefill `ids`; the first `cache_point` tokens come from / go to the prefix store."""
        if self.opts.prefix_cache and 0 < cache_point <= len(ids):
            hit = self.prefix_store.get(ids[:cache_point])
            if hit is not None:
                t = time.perf_counter()
                cache = C.restore(hit[0])
                m.snapshot_copies += 1
                m.snapshot_time += time.perf_counter() - t
                m.prefix_hit_tokens += cache_point
                h = hit[1]
                if cache_point < len(ids):
                    h = self.prefill(ids[cache_point:], cache, m)
                return cache, h
            cache = self.new_cache()
            h = self.prefill(ids[:cache_point], cache, m)
            self.prefix_store.put(ids[:cache_point], cache, h)
            if cache_point < len(ids):
                h = self.prefill(ids[cache_point:], cache, m)
            return cache, h
        cache = self.new_cache()
        return cache, self.prefill(ids, cache, m)

    def snapshot(self, cache, m: Metrics):
        t = time.perf_counter()
        s = C.snapshot(cache)
        m.snapshot_time += time.perf_counter() - t
        m.snapshot_copies += 1
        return s

    def restore(self, snap, m: Metrics):
        t = time.perf_counter()
        c = C.restore(snap)
        m.snapshot_time += time.perf_counter() - t
        m.snapshot_copies += 1
        return c

    # -- token choice --------------------------------------------------------------
    def _choose(self, state, h: torch.Tensor, m: Metrics) -> int:
        o = self.opts
        t0 = time.perf_counter()
        entry = None
        if o.mask_cache:
            m.mask_lookups += 1
            entry = self.masker.lookup(state)
            if entry is not None:
                m.mask_cache_hits += 1
        if entry is None and o.sparse_head and self.masker.is_small_state(state):
            entry = self.masker.allowed(state)
            m.mask_computes += 1
        t1 = time.perf_counter()
        m.mask_time += t1 - t0
        if entry is not None and o.sparse_head and entry.size <= o.sparse_max:
            if entry.size == 0:
                raise RuntimeError("no allowed tokens in state")
            scores = self.head.sparse(h, entry.ids)
            tok = int(entry.ids[int(torch.argmax(scores))])
            m.sparse_steps += 1
            m.head_time += time.perf_counter() - t1
            return tok
        scores = self.head.dense(h)
        m.dense_steps += 1
        t2 = time.perf_counter()
        m.head_time += t2 - t1
        if o.argmax_first:
            m.argmax_first_tries += 1
            tok = int(torch.argmax(scores))
            ok = self.masker.token_ok(state, tok)
            m.mask_time += time.perf_counter() - t2
            if ok:
                m.argmax_first_hits += 1
                return tok
        t3 = time.perf_counter()
        if entry is None:
            entry = self.masker.allowed(state)
            m.mask_computes += 1
        if entry.size == 0:
            raise RuntimeError("no allowed tokens in state")
        mask = entry.as_bool(scores.shape[0])
        scores = scores.masked_fill(~mask, float("-inf"))
        tok = int(torch.argmax(scores))
        m.mask_time += time.perf_counter() - t3
        return tok

    def _mark_first(self, m: Metrics):
        if m.ttft is None:
            m.ttft = time.perf_counter() - m.t_start

    # -- generation ------------------------------------------------------------------
    def generate_constrained(self, cache, h: torch.Tensor, root: Node, max_new_tokens: int, m: Metrics) -> bytes:
        state = ((F.VALUE, root),)
        out = bytearray()
        n = 0
        tb = self.vocab.token_bytes
        while state:
            if n >= max_new_tokens:
                out += F.shortest_completion(state)
                m.budget_cutoffs += 1
                break
            if self.opts.jump_forward:
                t = time.perf_counter()
                fb = F.forced_bytes(state)
                m.mask_time += time.perf_counter() - t
                if fb:
                    covered, ids = encode_forced(self.tok, self.vocab, fb)
                    if covered and self.opts.token_healing:
                        covered, ids = heal(self.vocab, covered, ids)
                    if covered:
                        state = F.advance(state, covered)
                        out += covered
                        self._mark_first(m)
                        if not state:
                            m.forced_tokens += len(ids)
                            break
                        t = time.perf_counter()
                        h = self.forward(ids, cache)
                        m.forced_time += time.perf_counter() - t
                        m.forced_forwards += 1
                        m.forced_tokens += len(ids)
                        n += len(ids)
                        continue
            tok = self._choose(state, h, m)
            self._mark_first(m)
            if tok in self.eos:
                break
            state = F.advance(state, tb[tok])
            if state is None:  # pragma: no cover - masker guarantees validity
                raise RuntimeError("chosen token rejected by state machine")
            out += tb[tok]
            m.gen_tokens += 1
            n += 1
            if not state:
                break
            t = time.perf_counter()
            h = self.forward([tok], cache)
            m.decode_time += time.perf_counter() - t
            m.decode_forwards += 1
        return bytes(out)

    def generate_free(self, cache, h: torch.Tensor, max_new_tokens: int, m: Metrics) -> str:
        """Unconstrained greedy decoding (prompt only)."""
        ids = []
        for _ in range(max_new_tokens):
            t = time.perf_counter()
            tok = int(torch.argmax(self.head.dense(h)))
            m.head_time += time.perf_counter() - t
            m.dense_steps += 1
            self._mark_first(m)
            if tok in self.eos:
                break
            ids.append(tok)
            m.gen_tokens += 1
            t = time.perf_counter()
            h = self.forward([tok], cache)
            m.decode_time += time.perf_counter() - t
            m.decode_forwards += 1
        return self.tok.decode(ids, skip_special_tokens=True)

    def finish(self, m: Metrics, cache=None):
        m.total_time = time.perf_counter() - m.t_start
        m.peak_rss_mb = max(m.peak_rss_mb, rss_mb())
        if cache is not None:
            m.cache_bytes = max(m.cache_bytes, C.cache_nbytes(cache))
        return m
