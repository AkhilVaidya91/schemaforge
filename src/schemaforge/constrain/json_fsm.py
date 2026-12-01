"""Byte-level incremental JSON acceptor driven by the schema node graph.

The state is an immutable tuple of frames (a stack), so clone() is free and
advance() returns a new state. Output is compact JSON (no whitespace).

Frame layouts (all plain tuples, so states are hashable and cheap to copy):
  (VALUE,  node)                                     expecting the first byte of a value
  (STRING, node, nchars, esc, utf8_pending)
  (NUMBER, node, nstate, ndigits)
  (LITERAL, node, candidates, pos)                    enum / const / true / false / null
  (OBJECT, node, phase, next_idx, key_cands, key_pos, cur_idx)
  (ARRAY,  node, phase, count)
"""
from __future__ import annotations

from .schema_ir import ArrayNode, LiteralsNode, Node, NumberNode, ObjectNode, StringNode, UnionNode

VALUE, STRING, NUMBER, LITERAL, OBJECT, ARRAY = range(6)

# object phases
O_OPEN, O_COMMA, O_KEY, O_COLON, O_VAL, O_AFTER = range(6)
# array phases
A_OPEN, A_COMMA, A_VAL, A_AFTER = range(4)
# number states
N_START, N_MINUS, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP = range(9)
N_DONE_OK = frozenset((N_ZERO, N_INT, N_FRAC, N_EXP))
NUM_DIGIT_CAP = 18  # total digits allowed in a number (stops runaway digit loops)
EXP_DIGIT_CAP = 3

QUOTE, BSLASH = 0x22, 0x5C
ESCAPES = frozenset(b'"\\/bfnrt')
HEX = frozenset(b"0123456789abcdefABCDEF")

# how many characters a single token can add; string-length buckets use it (set by vocab)
LEN_BUCKET_MARGIN = 64

State = tuple

# strict UTF-8: lead bytes whose first continuation byte has a narrower range
# pend code -> (lowest, highest allowed byte, pend afterwards)
_UTF8_FIRST_CONT = {4: (0xA0, 0xBF, 1), 5: (0x80, 0x9F, 1), 6: (0x90, 0xBF, 2), 7: (0x80, 0x8F, 2)}


def _complete(rest: tuple) -> tuple:
    """A value just finished: tell the parent frame."""
    if not rest:
        return ()
    p = rest[-1]
    if p[0] == OBJECT:
        return rest[:-1] + ((OBJECT, p[1], O_AFTER, p[3], (), 0, -1),)
    if p[0] == ARRAY:
        return rest[:-1] + ((ARRAY, p[1], A_AFTER, p[3] + 1),)
    raise AssertionError("bad parent frame")


def _start(rest: tuple, node: Node, b: int):
    if isinstance(node, UnionNode):
        node = node.by_first.get(b)
        if node is None:
            return None
    k = node.kind
    if k == "string":
        if b == QUOTE:
            return rest + ((STRING, node, 0, 0, 0),)
        return None
    if k == "number":
        return _num(rest, node, N_START, 0, b)
    if k == "literals":
        vals = node.values
        cands = tuple(i for i, v in enumerate(vals) if v[0] == b)
        if not cands:
            return None
        if len(cands) == 1 and len(vals[cands[0]]) == 1:
            return _complete(rest)
        return rest + ((LITERAL, node, cands, 1),)
    if k == "object":
        if b == 0x7B:
            return rest + ((OBJECT, node, O_OPEN, 0, (), 0, -1),)
        return None
    if k == "array":
        if b == 0x5B:
            return rest + ((ARRAY, node, A_OPEN, 0),)
        return None
    return None


def _num(rest: tuple, node: NumberNode, st: int, nd: int, b: int):
    digit = 0x30 <= b <= 0x39
    integer = node.integer
    nst = -1
    if st == N_START:
        if b == 0x2D:
            nst = N_MINUS
        elif b == 0x30:
            nst, nd = N_ZERO, nd + 1
        elif digit:
            nst, nd = N_INT, nd + 1
    elif st == N_MINUS:
        if b == 0x30:
            nst, nd = N_ZERO, nd + 1
        elif digit:
            nst, nd = N_INT, nd + 1
    elif st == N_ZERO:
        if b == 0x2E and not integer:
            nst = N_DOT
        elif (b == 0x65 or b == 0x45) and not integer:
            nst = N_E
    elif st == N_INT:
        if digit and nd < NUM_DIGIT_CAP:
            nst, nd = N_INT, nd + 1
        elif b == 0x2E and not integer and nd < NUM_DIGIT_CAP:  # a fraction digit must still fit
            nst = N_DOT
        elif (b == 0x65 or b == 0x45) and not integer:
            nst = N_E
    elif st == N_DOT:
        if digit and nd < NUM_DIGIT_CAP:
            nst, nd = N_FRAC, nd + 1
    elif st == N_FRAC:
        if digit and nd < NUM_DIGIT_CAP:
            nst, nd = N_FRAC, nd + 1
        elif b == 0x65 or b == 0x45:
            nst = N_E
    elif st == N_E:
        if b == 0x2B or b == 0x2D:
            nst, nd = N_ESIGN, 0
        elif digit:
            nst, nd = N_EXP, 1
    elif st == N_ESIGN:
        if digit:
            nst, nd = N_EXP, 1
    elif st == N_EXP:
        if digit and nd < EXP_DIGIT_CAP:
            nst, nd = N_EXP, nd + 1
    if nst >= 0:
        return rest + ((NUMBER, node, nst, nd),)
    if st in N_DONE_OK:
        # the number ends here; this byte belongs to the parent
        return step(_complete(rest), b)
    return None


def step(stack: State, b: int):
    """Consume one byte. Returns the new state, or None if the byte is not allowed."""
    if not stack:
        return None
    top = stack[-1]
    k = top[0]
    rest = stack[:-1]
    if k == STRING:
        _, node, n, esc, pend = top
        if pend:
            if pend <= 3:
                if 0x80 <= b <= 0xBF:
                    return rest + ((STRING, node, n, 0, pend - 1),)
                return None
            lo, hi, after = _UTF8_FIRST_CONT[pend]
            if lo <= b <= hi:
                return rest + ((STRING, node, n, 0, after),)
            return None
        if esc:
            if esc == 1:
                if b in ESCAPES:
                    return rest + ((STRING, node, n + 1, 0, 0),)
                if b == 0x75:  # \u
                    return rest + ((STRING, node, n, 14, 0),)
                return None
            if b in HEX:
                esc -= 1
                if esc == 10:
                    return rest + ((STRING, node, n + 1, 0, 0),)
                return rest + ((STRING, node, n, esc, 0),)
            return None
        if b == QUOTE:
            if n >= node.min_len:
                return _complete(rest)
            return None
        mx = node.max_len
        if mx is not None and n >= mx:
            return None
        if b == BSLASH:
            return rest + ((STRING, node, n, 1, 0),)
        if b < 0x20:
            return None
        if b < 0x80:
            return rest + ((STRING, node, n + 1, 0, 0),)
        if 0xC2 <= b <= 0xDF:
            return rest + ((STRING, node, n + 1, 0, 1),)
        if 0xE0 <= b <= 0xEF:
            return rest + ((STRING, node, n + 1, 0, 4 if b == 0xE0 else 5 if b == 0xED else 2),)
        if 0xF0 <= b <= 0xF4:
            return rest + ((STRING, node, n + 1, 0, 6 if b == 0xF0 else 7 if b == 0xF4 else 3),)
        return None
    if k == VALUE:
        return _start(rest, top[1], b)
    if k == NUMBER:
        return _num(rest, top[1], top[2], top[3], b)
    if k == LITERAL:
        _, node, cands, pos = top
        vals = node.values
        new = tuple(c for c in cands if len(vals[c]) > pos and vals[c][pos] == b)
        if new:
            if len(new) == 1 and len(vals[new[0]]) == pos + 1:
                return _complete(rest)
            return rest + ((LITERAL, node, new, pos + 1),)
        if any(len(vals[c]) == pos for c in cands):
            return step(_complete(rest), b)
        return None
    if k == OBJECT:
        _, node, phase, nxt, kc, kp, cur = top
        if phase == O_KEY:
            kb = node.key_bytes
            new = tuple(c for c in kc if kb[c][kp] == b)
            if not new:
                return None
            if len(new) == 1 and len(kb[new[0]]) == kp + 1:
                return rest + ((OBJECT, node, O_COLON, new[0] + 1, (), 0, new[0]),)
            return rest + ((OBJECT, node, O_KEY, nxt, new, kp + 1, -1),)
        if phase == O_OPEN or phase == O_COMMA:
            if b == QUOTE:
                cands = node.allowed[nxt]
                if cands:
                    return rest + ((OBJECT, node, O_KEY, nxt, cands, 1, -1),)
                return None
            if b == 0x7D and phase == O_OPEN and node.can_close[nxt]:
                return _complete(rest)
            return None
        if phase == O_COLON:
            if b == 0x3A:
                return rest + ((OBJECT, node, O_VAL, nxt, (), 0, cur), (VALUE, node.props[cur][1]))
            return None
        if phase == O_AFTER:
            if b == 0x2C:
                if node.allowed[nxt]:
                    return rest + ((OBJECT, node, O_COMMA, nxt, (), 0, -1),)
                return None
            if b == 0x7D and node.can_close[nxt]:
                return _complete(rest)
            return None
        return None
    if k == ARRAY:
        _, node, phase, cnt = top
        if phase == A_AFTER:
            if b == 0x2C and (node.max_items is None or cnt < node.max_items):
                return rest + ((ARRAY, node, A_COMMA, cnt),)
            if b == 0x5D and cnt >= node.min_items:
                return _complete(rest)
            return None
        if phase == A_OPEN and b == 0x5D:
            if node.min_items == 0:
                return _complete(rest)
            return None
        if phase in (A_OPEN, A_COMMA):
            if node.max_items is not None and cnt >= node.max_items:
                return None
            return _start(rest + ((ARRAY, node, A_VAL, cnt),), node.items, b)
        return None
    return None


def advance(stack: State, data: bytes):
    for b in data:
        stack = step(stack, b)
        if stack is None:
            return None
    return stack


def is_done(stack: State) -> bool:
    return stack == ()


def can_stop(stack: State) -> bool:
    """True if the output so far is a complete JSON value (an end-of-text token may follow)."""
    if not stack:
        return True
    if len(stack) != 1:
        return False
    top = stack[0]
    if top[0] == NUMBER:
        return top[2] in N_DONE_OK
    if top[0] == LITERAL:
        vals = top[1].values
        return any(len(vals[c]) == top[3] for c in top[2])
    return False


def _string_free(top) -> bool:
    """In a string body where both a plain character and other bytes are allowed."""
    return top[0] == STRING and top[3] == 0 and top[4] == 0 and (top[1].max_len is None or top[2] < top[1].max_len)


def next_bytes(stack: State, limit: int = 256) -> list[int]:
    out = []
    for b in range(256):
        if step(stack, b) is not None:
            out.append(b)
            if len(out) >= limit:
                break
    return out


def forced_bytes(stack: State, max_len: int = 256) -> bytes:
    """Text with exactly one possible continuation (structure, keys, unique enum tails)."""
    out = bytearray()
    while stack and len(out) < max_len:
        top = stack[-1]
        if _string_free(top):
            break
        if top[0] == NUMBER and top[2] in (N_INT, N_FRAC, N_EXP, N_START, N_MINUS, N_DOT, N_ESIGN):
            break
        if can_stop(stack) and stack:
            break  # a top-level scalar could end here
        nb = next_bytes(stack, limit=2)
        if len(nb) != 1:
            break
        out.append(nb[0])
        stack = step(stack, nb[0])
    return bytes(out)


_FILL_PRIORITY = b'"]},0n:a'


def shortest_completion(stack: State, max_steps: int = 20000) -> bytes:
    """Close the JSON quickly (used when the token budget runs out)."""
    out = bytearray()
    for _ in range(max_steps):
        if not stack or can_stop(stack):
            return bytes(out)
        top = stack[-1]
        nxt = None
        if top[0] == OBJECT and top[2] in (O_OPEN, O_AFTER):
            node = top[1]
            if node.can_close[top[3]]:
                nxt = 0x7D
        if nxt is None:
            for b in _FILL_PRIORITY:
                if step(stack, b) is not None:
                    nxt = b
                    break
        if nxt is None:
            nb = next_bytes(stack, limit=1)
            if not nb:
                raise RuntimeError("state machine has no continuation")
            nxt = nb[0]
        out.append(nxt)
        stack = step(stack, nxt)
    raise RuntimeError("could not complete JSON")


def state_key(stack: State):
    """Hashable abstract state used as the token-mask cache key (string contents dropped)."""
    out = []
    for f in stack:
        if f[0] == STRING:
            node, n = f[1], f[2]
            if n >= node.min_len and (node.max_len is None or node.max_len - n >= LEN_BUCKET_MARGIN):
                n = -1
            out.append((STRING, node.id, n, f[3], f[4]))
        elif f[0] == NUMBER:
            nd = f[3]
            cap = EXP_DIGIT_CAP if f[2] in (N_EXP, N_ESIGN) else NUM_DIGIT_CAP
            out.append((NUMBER, f[1].id, f[2], nd if nd >= cap - 4 else -1))
        else:
            out.append((f[0], f[1].id) + f[2:])
    return tuple(out)


class JsonFSM:
    """Object wrapper with the plan's API: clone(), advance(), forced_bytes(), allowed_classes()."""

    __slots__ = ("state", "root")

    def __init__(self, root: Node, state: State | None = None):
        self.root = root
        self.state = ((VALUE, root),) if state is None else state

    def clone(self) -> "JsonFSM":
        return JsonFSM(self.root, self.state)

    def advance(self, data: bytes) -> bool:
        st = advance(self.state, data)
        if st is None:
            return False
        self.state = st
        return True

    def accepts(self, data: bytes) -> bool:
        return advance(self.state, data) is not None

    def forced_bytes(self) -> bytes:
        return forced_bytes(self.state)

    def is_done(self) -> bool:
        return is_done(self.state)

    def can_stop(self) -> bool:
        return can_stop(self.state)

    def allowed_classes(self) -> str:
        if not self.state:
            return "end"
        top = self.state[-1]
        if top[0] == STRING:
            if top[4]:
                return "utf8_continuation"
            if top[3]:
                return "escape"
            return "string_body"
        if top[0] == NUMBER:
            return "number"
        return "structural"

    def key(self):
        return state_key(self.state)

    def completion(self) -> bytes:
        return shortest_completion(self.state)
