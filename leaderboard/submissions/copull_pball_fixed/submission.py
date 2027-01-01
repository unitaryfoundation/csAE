"""Fixed Budget Credible Mass for real amplitude estimation.

Natsuki Yamaguchi, Copull
https://copull.ai
https://github.com/copull-ai/proofs
"""

import math
import numpy as np
from leaderboard.schema_and_api import AdaptiveAESubmission


def _ladder(top, density=5.1):
    counts = {0: 6}
    x = float(top) + 0.5
    hi = x
    while x >= 1.0:
        d = max(1, int(x))
        counts[d] = counts.get(d, 0) + 1
        x *= math.exp(-1.0 / (density + 0.78 * math.log(hi / x)))
    ds = sorted(counts)
    return ds, [counts[d] for d in ds]


def _interval(weights, indices, height, m, k, mix):
    # Keep disjoint modes. Long empty gaps can be replaced by 2k + 2
    # zeros because no eligible interval can join cells across such a gap.
    span = int(indices[-1] - indices[0]) + 1
    if span <= 2 * m:
        center = float(np.dot(weights, indices - indices[0] + .5) / weights.sum())
        center = min(m, max(span - m, center))
        return (int(indices[0]) + center) / height, 1.0, 1.0
    compressed = span > 3 * len(indices) + 32
    if compressed:
        ids = np.empty(len(indices), dtype=np.intp)
        ids[0] = 0
        np.cumsum(np.minimum(np.diff(indices), 2 * k + 3), out=ids[1:])
        span = int(ids[-1]) + 1
    else:
        ids = indices - indices[0]
    c = np.zeros(span + 2 * k + 3, dtype=np.float64)
    c[ids + (k + 2)] = weights
    c.cumsum(out=c)
    inner = c[k + m + 1:-k + m - 1] - c[k - m + 1:-k - m - 1]
    outer = c[2 * k + 1:-1] - c[1:-2 * k - 1]
    value = inner + mix * outer
    j = int(value.argmax())
    j = min(span, max(1, j))
    slope = value[j + 1] - value[j - 1]
    curve = 2.0 * value[j] - value[j + 1] - value[j - 1]
    shift = min(0.5, max(-0.5, 0.5 * slope / max(curve, 1.e-30)))
    # Map the chosen center back via an occupied neighbor.
    if compressed:
        h = min(len(ids) - 1, int(ids.searchsorted(j - k)))
        offset = int(indices[h] - ids[h])
    else:
        offset = int(indices[0])
    point = (j + shift + offset) / height

    def coverage(arr):
        v = arr[j]
        slope = arr[j + 1] - arr[j - 1]
        curve = arr[j + 1] + arr[j - 1] - 2 * v
        return (v + .5 * shift * (slope + shift * curve)) / c[-1]

    return min(1.0, max(0.0, point)), coverage(inner), coverage(outer)


def _pair(ix, w, angles, rem, n, m, k, mix, eta):
    # For every split consider all four joint results. Work with
    # unnormalized masses so the predictive probabilities cancel.
    lo, hi = max(0, rem - n), rem // 2
    stride = max(1, (hi - lo) // 35)
    a = np.arange(lo, hi + 1, stride)
    b = rem - a
    take = w > w.max() * 1.5e-4
    index = ix[take]
    weights = w[take]
    if len(index) > 160:
        cdf = weights.cumsum()
        ids = cdf.searchsorted(((np.arange(160) + .5) / 160) * cdf[-1])
        index, h = np.unique(index[ids], return_counts=True)
        weights = h.astype(np.float32)
    centers = np.unique(np.concatenate((index + m, index + k)))
    delta = index[None, :] - centers[:, None]
    mask = ((delta >= -m) & (delta < m)).astype(np.float32)
    mask += np.float32(mix) * ((delta >= -k) & (delta < k))
    mask *= weights
    total = mask.sum(1)
    keep = total > 0.035 * total.max()
    mask = mask[keep]
    total = total[keep, None]
    freq = 2 * np.concatenate((a, b)) + 1
    p = (0.5 + 0.5 * (1 - eta) ** freq
         * np.cos(np.outer(angles[index], 2 * freq))).astype(np.float32)
    p1, p2 = p[:, :len(a)], p[:, len(a):]
    if lo == 0:
        p1[:, 0] = 1.0
    m1 = mask @ p1
    m2 = mask @ p2
    both = mask @ (p1 * p2)
    ev = (both.max(0) + (m1 - both).max(0) + (m2 - both).max(0)
          + (total - m1 - m2 + both).max(0))
    j = int(ev.argmax())
    return [int(b[j]), int(a[j])] if a[j] else [int(b[j])]


class FixedCredibleMass(AdaptiveAESubmission):
    name = "Fixed Budget Credible Mass"
    track = "adaptive-fixed-budget"
    ratio = 4.52
    target = 1.438
    power = .653
    price = .834
    blend = 1.3
    boot = .013
    probes = 48
    m = 4
    k = 6
    shape = 1.27
    density = 53

    def __init__(self):
        self.key = None

    def _plan(self, n, budget, eta):
        self.size = max(96, round(self.m * budget / self.target))
        grid = np.arcsin((np.arange(self.size) + 0.5) / self.size)
        self.angle = grid
        ds, ss = _ladder(min(n, max(1, round(n * self.boot))))
        self.initial = ds, ss
        self.setup = sum(max(1, d) * s for d, s in zip(ds, ss))
        menu = list(range(min(n, 42) + 1))
        while menu[-1] < n:
            menu.append(min(n, menu[-1] + max(1, round(menu[-1] / self.density))))
        self.menu = np.asarray(menu, dtype=np.intp)
        self.depths = menu
        self.mult = np.maximum(1, self.menu).astype(np.float32) ** (-self.price)
        # Each pair gives square roots of the two Bernoulli probabilities.
        deg = 2 * self.menu + 1
        pairs = np.empty((self.size, len(menu), 2), dtype=np.float32)
        for start in range(0, self.size, 512):
            sl = slice(start, start + 512)
            arg = np.outer(grid[sl], deg)
            if eta:
                p = (1 + (1 - eta) ** deg * np.cos(2 * arg)) * 0.5
                pairs[sl, :, 0] = np.sqrt(p)
                pairs[sl, :, 1] = np.sqrt(1 - p)
            else:
                pairs[sl, :, 0] = np.abs(np.cos(arg))
                pairs[sl, :, 1] = np.abs(np.sin(arg))
        # Maintain the square root of the posterior. Quadrature nodes
        # are then dense enough even on low-probability side lobes.
        self.likelihood = np.ascontiguousarray(
            pairs.reshape(self.size, -1).T)
        np.maximum(self.likelihood, 1.e-12, out=self.likelihood)
        jj = self.menu.searchsorted(ds)
        p0 = self.likelihood[2 * jj]
        p1 = self.likelihood[2 * jj + 1]
        self.logit = np.log(p0) - np.log(p1)
        self.bias = np.asarray(ss, dtype=np.float32) @ np.log(p1)
        # Adjust the overlap score without modifying the physical filter.
        # This gives extra weight to probes with a steep central slope.
        if self.shape != 1.0:
            pairs **= self.shape
            norm = np.sqrt(pairs[:, :, 0] ** 2 + pairs[:, :, 1] ** 2)
            pairs /= norm[:, :, None]
        self.pairs = pairs.reshape(self.size, -1)
        self.importance = 2 * self.power - 1
        self.quantiles = ((np.arange(self.probes, dtype=np.float32) + 0.5)
                          / self.probes)
        self.key = n, budget, eta

    def run_trial(self, oracle, target_scale_or_budget, rng):
        n = max(1, int(target_scale_or_budget))
        if oracle.max_depth_cap is not None:
            n = min(n, int(oracle.max_depth_cap))
        budget = max(1, round(self.ratio * n))
        if oracle.max_query_budget is not None:
            budget = min(budget, int(oracle.max_query_budget))
        eta = float(oracle.eta)
        if n < 2:
            p = oracle.measure(0, budget) / budget
            return math.sqrt(min(1.0, max(0.0, (1.0 - 0.5 * eta - p)
                                               / max(1.e-15, 1.0 - eta))))
        if self.key != (n, budget, eta):
            self._plan(n, budget, eta)
        if self.setup > budget:
            p = oracle.measure(0, budget) / budget
            return math.sqrt(min(1.0, max(0.0, (1.0 - 0.5 * eta - p)
                                               / max(1.e-15, 1.0 - eta))))
        y = oracle.measure_batch(*self.initial)
        logw = np.asarray(y, dtype=np.float32) @ self.logit + self.bias
        # Uniform amplitude cells include the cos(theta) Jacobian.
        logw -= logw.max()
        ix = np.flatnonzero(logw > -7.)
        w = np.exp(logw[ix])
        q = self.setup
        step = 0
        while q < budget:
            rem = budget - q
            if step % 4 == 2:
                peak = w.max()
                active = w >= peak * .00055
                ix = ix[active]
                w = w[active] / peak
            # Cost-weighted expected separation of two posterior
            # draws. The binary affinity factors into two inner products.
            cdf = w.cumsum()
            pos = cdf.searchsorted(self.quantiles * cdf[-1])
            importance = w[pos] ** self.importance
            root = importance @ self.pairs[ix[pos]]
            np.square(root, out=root)
            total = importance.sum()
            gain = total * total - root[0::2] - root[1::2]
            j = int((gain * self.mult).argmax())
            d = self.depths[j]
            if rem <= 2 * n and (rem <= 2.14 * max(1, d) or step >= 65):
                ds = _pair(ix, w * w, self.angle, rem, n, self.m, self.k,
                           self.blend, eta)
                counts = oracle.measure_batch(ds, [1] * len(ds))
                for depth, result in zip(ds, counts):
                    degree = 2 * depth + 1
                    p = (0.5 + 0.5 * (1 - eta) ** degree
                         * np.cos(2 * degree * self.angle[ix]))
                    w *= np.maximum(1.e-14, p if result else 1.0 - p) ** .5
                break
            if d > rem or step >= 72:
                d = min(n, rem)
                j = -1
            y = oracle.measure(d, 1)
            if j < 0:
                deg = 2 * d + 1
                p = 0.5 + 0.5 * (1 - eta) ** deg * np.cos(2 * deg * self.angle[ix])
                w *= np.maximum(1.e-14, p if y else 1 - p) ** .5
            else:
                w *= self.likelihood[2 * j + (0 if y else 1), ix]
            q += max(1, d)
            step += 1
        w = w * w
        return float(_interval(w, ix, self.size, self.m, self.k, self.blend)[0])
