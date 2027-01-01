"""Coprime Modal Intervals for real amplitude estimation.

Natsuki Yamaguchi, Copull
https://copull.ai
https://github.com/copull-ai/proofs
"""

import math
import numpy as np
from leaderboard.schema_and_api import NonAdaptiveAESubmission


# A schedule is a multiset of depths. Repeated entries are combined in
# one request. The anchor at the cap is retained throughout the design.
_DESIGNS = {
    125: (
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 5, 5, 6, 6,
        7, 8, 9, 12, 13, 14, 15, 16, 18, 23, 27, 28, 29, 31,
        34, 44, 45, 57, 59, 61, 77, 80, 90, 91, 121, 123, 124, 125,
    ),
    260: (
        0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 5, 5, 6,
        7, 8, 9, 10, 11, 12, 13, 14, 19, 20, 22, 23, 26, 28,
        38, 39, 47, 48, 50, 64, 66, 77, 87, 97, 100, 128, 129, 130,
        161, 173, 197, 257, 258, 259, 260,
    ),
    540: (
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 5, 5, 6,
        7, 8, 9, 10, 11, 12, 13, 17, 18, 20, 22, 25, 26, 35,
        44, 45, 55, 64, 65, 66, 77, 82, 88, 111, 130, 143, 160, 169,
        180, 200, 238, 256, 286, 288, 347, 361, 402, 456, 538, 539, 540,
    ),
    1000: (
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 5, 6, 7,
        8, 9, 10, 12, 13, 14, 15, 16, 18, 20, 24, 26, 28, 34,
        38, 42, 50, 51, 64, 70, 84, 98, 114, 129, 140, 143, 144, 167,
        190, 228, 261, 288, 300, 312, 351, 404, 470, 522, 574, 577, 705, 715,
        996, 997, 998, 1000,
    ),
}


def _schedule(cap):
    if cap in _DESIGNS:
        return np.unique(_DESIGNS[cap], return_counts=True)
    counts = {0: 8}
    x = float(cap) + .5
    while x >= 1:
        d = min(cap, int(x))
        counts[d] = counts.get(d, 0) + 1
        x *= math.exp(-1.0 / 9.9)
    if cap > 1:
        counts[cap - 1] = max(1, counts.get(cap - 1, 0))
    ds = sorted(counts)
    return ds, [counts[i] for i in ds]


def _likelihood(ds, ss, size):
    # Uniform amplitude cells correspond to cos(theta) dtheta.
    theta = np.arcsin((np.arange(size) + .5) / size)
    p = np.cos(np.outer(2 * ds + 1, theta)) ** 2
    np.clip(p, 1.e-14, 1 - 1.e-14, out=p)
    base = np.log1p(-p)
    return np.log(p) - base, ss @ base


class ModalIntervals(NonAdaptiveAESubmission):
    name = "Coprime Modal Intervals"
    track = "non-adaptive"
    num_rounds = 1
    radius = 2.19
    inner = 5
    outer = 8
    blend = 2.2
    cells = 12

    def __init__(self):
        self.cap = None
        self.key = None

    def get_schedule(self, scale_nmax):
        cap = int(scale_nmax)
        if cap != self.cap:
            d, s = _schedule(cap)
            self.schedule = tuple(map(int, d)), tuple(map(int, s))
            self.cap = cap
        return self.schedule

    def _plan(self, key):
        d, s = (np.asarray(z, dtype=np.int64) for z in key)
        q = int(np.maximum(d, 1) @ s)
        width = self.cells
        blocks = max(12, round(q * self.inner / (width * self.radius)))
        self.size = blocks * width
        self.start = d <= .104 * d.max()
        self.gates, self.initial = _likelihood(d[self.start], s[self.start], blocks)
        slope, bias = _likelihood(d, s, self.size)
        self.table = np.ascontiguousarray(slope.T, dtype=np.float32).reshape(
            blocks, width, len(d))
        self.base = bias.astype(np.float32).reshape(blocks, width)
        self.key = key

    def _estimate_block(self, observations):
        # The coarse likelihood only screens cells. Recompute the full
        # likelihood in every retained block, including both neighbors.
        coarse = np.einsum("ij,jk->ik", observations[:, self.start],
                           self.gates, optimize=False)
        coarse += self.initial
        mask = coarse > coarse.max(axis=1, keepdims=True) - 16.
        keep = mask.copy()
        keep[:, 1:] |= mask[:, :-1]
        keep[:, :-1] |= mask[:, 1:]
        row, col = np.nonzero(keep)
        width = self.cells
        m, k = self.inner, self.outer
        # Compress unoccupied runs, retaining enough zeros that no
        # interval straddles both sides of any compressed gap.
        gaps = (row[1:] == row[:-1]) & (col[1:] > col[:-1] + 1)
        pos = np.arange(len(row), dtype=np.intp)
        pos[1:] += gaps.cumsum() * ((2 * k + 2 + width) // width)
        first = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        pos -= pos[first][row]
        blocks = int(pos.max()) + 1
        weights = np.zeros((len(observations), blocks, width), dtype=np.float32)
        y = observations.astype(np.float32, copy=False)
        values = np.empty((len(row), width), dtype=np.float32)
        # Bound gather buffers even for a batch of ambiguous observations.
        for start in range(0, len(row), 4096):
            sl = slice(start, start + 4096)
            values[sl] = np.einsum("ijk,ik->ij", self.table[col[sl]],
                                    y[row[sl]], optimize=False)
        values += self.base[col]
        peak = np.maximum.reduceat(values.max(axis=1), first)
        values -= peak[row, None]
        np.maximum(values, -65., out=values)
        np.exp(values, out=values)
        weights[row, pos] = values
        # Exact moving sums on the retained fine cells. The best
        # continuous center is interpolated from neighboring boundaries.
        c = np.zeros((len(y), blocks * width + 2 * k + 3), dtype=np.float64)
        np.cumsum(weights.reshape(len(y), -1), axis=1, dtype=np.float64,
                  out=c[:, k + 2:-k - 1])
        c[:, -k - 1:] = c[:, -k - 2:-k - 1]
        v = c[:, k + m + 1:-k + m - 1] - c[:, k - m + 1:-k - m - 1]
        v += self.blend * (c[:, 2 * k + 1:-1] - c[:, 1:-2 * k - 1])
        v += 1.e-9 * (c[:, k + 2:-k] - c[:, k:-k - 2])
        j = np.clip(v.argmax(axis=1), 1, blocks * width - 1)
        h = np.arange(len(y))
        lo, mid, hi = v[h, j - 1], v[h, j], v[h, j + 1]
        shift = np.clip(.5 * (hi - lo) / np.maximum(2 * mid - lo - hi, 1.e-13),
                        -.5, .5)
        # Locate an occupied block in the winning outer interval.
        where = np.searchsorted(row * blocks + pos,
                                h * blocks + np.maximum(0, (j - k) // width))
        offset = width * (col[where] - pos[where])
        return np.clip((j + shift + offset) / self.size, 0., 1.)

    def estimate(self, depths, shots, counts):
        key = tuple(depths), tuple(shots)
        if key != self.key:
            self._plan(key)
        y = np.asarray(counts, dtype=np.float64)
        if y.ndim == 1:
            return float(self._estimate_block(y[None, :])[0])
        out = np.empty(len(y))
        batch = min(256, max(1, 1048576 // self.size))
        for start in range(0, len(y), batch):
            sl = slice(start, start + batch)
            out[sl] = self._estimate_block(y[sl])
        return out
