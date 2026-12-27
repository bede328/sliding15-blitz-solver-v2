"""Exact 15-puzzle solver: bucket A* guided by additive pattern databases.

Three partitions of the 15 tiles into three groups of five.  For every
group a precomputed table (tables.txt, base64 + LZMA) holds, for every
placement of the group's five tiles, how many moves of those tiles are
needed beyond their Manhattan distance (the disjoint/additive pattern
database value minus Manhattan).  The first group of the first
partition is blank-aware: its table is also indexed by the blank
position and stores the residual halved, packed two per byte.  The
other tables minimise over the blank position.  Summing the three
groups of a partition plus the total Manhattan distance is an
admissible lower bound; each partition is also read on the transposed
board, giving six readings whose maximum guides A*.  The search
expands deepest-first within each f value (bucket A*).
"""
import base64
import lzma
import os
import sys

PARTS = (
    ((7, 11, 12, 14, 15), (1, 2, 3, 4, 8), (5, 6, 9, 10, 13)),
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 3, 6, 7), (4, 8, 11, 12, 15), (5, 9, 10, 13, 14)),
)
GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))
PHI = [0] * 16
for _t in range(1, 16):
    _r, _c = divmod(_t - 1, 4)
    PHI[_t] = _c * 4 + _r + 1
TRANSP = [(p % 4) * 4 + p // 4 for p in range(16)]


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        data = lzma.decompress(base64.b64decode(fh.read()))
    tabs = [data[:1 << 23]]
    rest = data[1 << 23:]
    for i in range(8):
        tabs.append(rest[i << 20:(i + 1) << 20])
    return tabs


TABS = load_tables()

DELTA = [[0] * 64 for _ in range(3)]
for _p in range(3):
    _slot = {}
    for _gi, _g in enumerate(PARTS[_p]):
        for _si, _t in enumerate(_g):
            _slot[_t] = (_gi, _si)
    for _t in range(1, 16):
        _gi, _si = _slot[_t]
        _gt, _st = _slot[PHI[_t]]
        for _dir, (_dc, _dt) in enumerate(((1, 4), (4, 1), (-1, -4), (-4, -1))):
            DELTA[_p][(_t << 2) | _dir] = (
                (_dc << (20 * _gi + 4 * _si)) + (_dt << (60 + 20 * _gt + 4 * _st)))

MOVES = []
for _b in range(16):
    _lst = []
    for _dir, (_dr, _dc) in enumerate(((0, -1), (-1, 0), (0, 1), (1, 0))):
        _r, _c = divmod(_b, 4)
        _rr, _cc = _r + _dr, _c + _dc
        if 0 <= _rr < 4 and 0 <= _cc < 4:
            _q = _rr * 4 + _cc
            _lst.append((_q, _q << 2, _dir, _q | ((_b + 1) << 4), (_q << 4) | _b))
    MOVES.append(tuple(_lst))

MANH = [[abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4) if t else 0
         for p in range(16)] for t in range(16)]
DMANH = bytes(
    max(0, min(2, MANH[t][b] - MANH[t][q] + 1)) if t else 1
    for t in range(16) for q in range(16) for b in range(16))


def solve(board):
    # Bucket A*: deepest-first within each f value.
    T0, T1, T2, T3, T4, T5, T6, T7, T8 = TABS
    pos = [0] * 16
    state = 0
    manh = 0
    for cell, t in enumerate(board):
        pos[t] = cell
        state |= t << (4 * cell)
        if t:
            manh += MANH[t][cell]
    blank = pos[0]
    idxs = []
    for p in range(3):
        idx = blank << 120 | TRANSP[blank] << 124
        for gi, g in enumerate(PARTS[p]):
            v = vt = 0
            for si, t in enumerate(g):
                v |= pos[t] << (4 * si)
                vt |= TRANSP[pos[PHI[t]]] << (4 * si)
            idx |= v << (20 * gi)
            idx |= vt << (60 + 20 * gi)
        idxs.append(idx)
    M = 0xFFFFF
    idxA, idxB, idxC = idxs

    def heur(nA, nB, nC):
        i = (nA & M) | (((nA >> 120) & 15) << 20)
        a = (((T0[i >> 1] >> ((i & 1) << 2)) & 15) << 1) + T1[(nA >> 20) & M] + T2[(nA >> 40) & M]
        i = ((nA >> 60) & M) | (((nA >> 124) & 15) << 20)
        b = (((T0[i >> 1] >> ((i & 1) << 2)) & 15) << 1) + T1[(nA >> 80) & M] + T2[(nA >> 100) & M]
        c = T3[nB & M] + T4[(nB >> 20) & M] + T5[(nB >> 40) & M]
        d = T3[(nB >> 60) & M] + T4[(nB >> 80) & M] + T5[(nB >> 100) & M]
        e = T6[nC & M] + T7[(nC >> 20) & M] + T8[(nC >> 40) & M]
        ff = T6[(nC >> 60) & M] + T7[(nC >> 80) & M] + T8[(nC >> 100) & M]
        return max(a, b, c, d, e, ff)

    h0 = manh + heur(idxA, idxB, idxC)
    buckets = [{} for _ in range(130)]
    maxg = [-1] * 130
    buckets[h0][0] = [(state, blank | (manh << 9), idxA, idxB, idxC)]
    maxg[h0] = 0
    seen = {state: 0}
    f = h0
    DA, DB, DC = DELTA
    while f < 130:
        mg = maxg[f]
        if mg < 0:
            f += 1
            continue
        stack = buckets[f].get(mg)
        if not stack:
            maxg[f] = mg - 1
            continue
        state, pack, idxA, idxB, idxC = stack.pop()
        g = mg
        if seen.get(state) != g:
            continue
        if state == GOAL:
            return g
        ng = g + 1
        blank = pack & 15
        prev = ((pack >> 4) & 31) - 1
        manh = pack >> 9
        bshift = blank << 2
        bb = (-blank << 120) + (-TRANSP[blank] << 124)
        for q, qshift, dirn, packbase, keylow in MOVES[blank]:
            if q == prev:
                continue
            t = (state >> qshift) & 15
            ns = state ^ (t << qshift) ^ (t << bshift)
            old = seen.get(ns)
            if old is not None and old <= ng:
                continue
            seen[ns] = ng
            bd = bb + (q << 120) + (TRANSP[q] << 124)
            nA = idxA + DA[(t << 2) | dirn] + bd
            nB = idxB + DB[(t << 2) | dirn] + bd
            nC = idxC + DC[(t << 2) | dirn] + bd
            nmanh = manh + DMANH[(t << 8) | keylow] - 1
            i = (nA & M) | (((nA >> 120) & 15) << 20)
            a = (((T0[i >> 1] >> ((i & 1) << 2)) & 15) << 1) + T1[(nA >> 20) & M] + T2[(nA >> 40) & M]
            i = ((nA >> 60) & M) | (((nA >> 124) & 15) << 20)
            b = (((T0[i >> 1] >> ((i & 1) << 2)) & 15) << 1) + T1[(nA >> 80) & M] + T2[(nA >> 100) & M]
            c = T3[nB & M] + T4[(nB >> 20) & M] + T5[(nB >> 40) & M]
            d = T3[(nB >> 60) & M] + T4[(nB >> 80) & M] + T5[(nB >> 100) & M]
            e = T6[nC & M] + T7[(nC >> 20) & M] + T8[(nC >> 40) & M]
            ff = T6[(nC >> 60) & M] + T7[(nC >> 80) & M] + T8[(nC >> 100) & M]
            best = a if a > b else b
            if c > best:
                best = c
            if d > best:
                best = d
            if e > best:
                best = e
            if ff > best:
                best = ff
            nf = ng + nmanh + best
            bkd = buckets[nf]
            s2 = bkd.get(ng)
            if s2 is None:
                bkd[ng] = s2 = []
            s2.append((ns, packbase | (nmanh << 9), nA, nB, nC))
            if ng > maxg[nf]:
                maxg[nf] = ng
            if nf < f:
                f = nf
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    if os.path.isdir(in_dir):
        for fn in sorted(os.listdir(in_dir)):
            if fn.endswith(".in"):
                name = fn
                break
    if name is None:
        nums = list(map(int, sys.stdin.read().split()))
        out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
        sys.stdout.write("\n".join(out) + ("\n" if out else ""))
        return
    with open(os.path.join(in_dir, name)) as fh:
        nums = list(map(int, fh.read().split()))
    out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
