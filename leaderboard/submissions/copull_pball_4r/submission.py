"""Batched Credible Mass for real amplitude estimation.

Natsuki Yamaguchi, Copull
https://copull.ai
https://github.com/copull-ai/proofs
"""

import math
import numpy as np
from leaderboard.schema_and_api import AdaptiveAESubmission


def _ladder(top, density, slope):
    counts = {}
    high = math.log(top + 0.5)
    y = high
    while y >= 0:
        d = max(0, round(math.exp(y) - 0.5))
        counts[d] = counts.get(d, 0) + 1
        y -= 1.0 / (density + slope * (high - y))
    counts[0] = max(7, math.ceil(density + slope * high))
    ds = sorted(counts)
    return ds, [counts[d] for d in ds]


def _interval(weights, indices, height, m, k, mix, refine=True):
    # Keep disjoint modes. Long empty gaps can be replaced by 2k + 2
    # zeros because no eligible interval can join cells across such a gap.
    span = int(indices[-1] - indices[0]) + 1
    if span <= 2 * m:
        center = float(np.dot(weights, indices - indices[0] + .5) / weights.sum())
        center = min(m, max(span - m, center))
        return (int(indices[0]) + center) / height, 1.0, 1.0
    compressed = span > 6 * len(indices) + 1200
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
    # Map the chosen center back via an occupied neighbor.
    if compressed:
        h = min(len(ids) - 1, int(ids.searchsorted(j - k)))
        offset = int(indices[h] - ids[h])
    else:
        offset = int(indices[0])
    if not refine:
        return (j + offset) / height, inner[j] / c[-1], outer[j] / c[-1]
    slope = value[j + 1] - value[j - 1]
    curve = 2.0 * value[j] - value[j + 1] - value[j - 1]
    shift = min(0.5, max(-0.5, 0.5 * slope / max(curve, 1.e-30)))
    point = (j + shift + offset) / height

    def coverage(arr):
        v = arr[j]
        slope = arr[j + 1] - arr[j - 1]
        curve = arr[j + 1] + arr[j - 1] - 2 * v
        return (v + .5 * shift * (slope + shift * curve)) / c[-1]

    return min(1.0, max(0.0, point)), coverage(inner), coverage(outer)


class BatchedCredibleMass(AdaptiveAESubmission):
    name = "Batched Credible Mass"
    track = "semi-adaptive"
    # The design and readout windows have different sizes. The narrower
    # pair anticipates information still available in the last round.
    rr = 0.24115
    ceiling = 8.57032
    m = 5
    k = 9
    blend = 1.40855
    read_m = 6
    read_k = 10
    read_mix = 1.06
    density = 4.05312
    slope = 0.4615
    first = 0.51111
    power = 0.76231
    cost_power = 0.62676
    sharpen = 1.51893
    quota = 1.73649
    frac2 = 0.38416
    frac3 = 0.56774
    d2 = 0.6086
    d3 = 0.94398
    stop = .98
    guard = .994
    marginal = 0.20715
    exponent = 0.25586
    premium = 0.48176
    particles = 40
    levels = 164

    def __init__(self):
        self.key = None

    def _plan(self, n, eta):
        self.size = 5 * max(26, round(self.m * n / (5 * self.rr)))
        angles = np.arcsin((np.arange(self.size) + .5) / self.size)
        ds, ss = _ladder(max(1, round(n * self.first)), self.density, self.slope)
        self.initial = ds, ss
        self.setup = sum(max(1, d) * s for d, s in zip(ds, ss))
        degree = 2 * np.asarray(ds) + 1
        p = .5 + .5 * ((1 - eta) ** degree)[:, None] * np.cos(
            np.outer(2 * degree, angles))
        p = np.clip(p, 1.e-14, 1 - 1.e-14)
        self.logit = (np.log(p) - np.log1p(-p)).astype(np.float32)
        self.bias = (np.asarray(ss) @ np.log1p(-p)).astype(np.float32)
        # A low-density pass over the opening data removes wide gaps.
        self.offset = np.arange(5)
        self.survey = np.ascontiguousarray(self.logit[:, 2::5])
        self.detail = np.ascontiguousarray(self.logit.T)
        self.window = np.zeros(2 * self.size + 2 * self.k + 1, dtype=np.float32)
        self.window[-self.m:] = self.window[:self.m] = 1.
        self.window[-self.k:] += self.blend
        self.window[:self.k] += self.blend
        # Cover the full depth range with higher density at the low end.
        k = min(n, self.levels)
        base = np.arange(k + 1, dtype=np.float64)
        u = base / k
        x = base + (n - k) * (.46 * u + .54 * u * u)
        menu = np.floor(x + .5 + .72 * ((.41421356 * base) % 1. - .5))
        self.grid = np.unique(np.r_[0, 1, menu, n]).astype(np.intp)
        self.charge = np.maximum(1, self.grid).astype(np.float32)
        self.setup_cost = self.charge + 0.01594 * n
        self.start2 = (self.setup_cost + 0.34307 * self.charge) ** (-self.cost_power)
        self.start3 = self.setup_cost ** (-self.cost_power - 0.07209)
        self.follow3 = self.setup_cost ** (-self.cost_power - 0.20749)
        self.tilt = (1 + self.charge / (n + 1)) ** (-0.16093)
        self.tilt_more = (1 + self.charge / (n + 1)) ** 0.27147
        self.ids = self.grid.tolist()
        self.costs = [max(1, d) for d in self.ids]
        extra = np.maximum(0, self.charge - self.charge[:, None])
        self.follow2 = (self.setup_cost + 0.34307 * extra) ** (-self.cost_power - 0.1354)
        marginal = self.marginal * self.m / self.size
        charges = self.charge + self.premium * extra
        charges[0] = (1. + self.premium) * self.charge
        charges[1:] *= 1.1569
        self.penalty = marginal * charges
        self.priority = charges ** (-self.exponent)
        self.priority[0] *= self.tilt
        self.priority[1:] *= self.tilt_more
        self.h2 = max(1, int(self.grid.searchsorted(round(self.d2 * n), side="right")))
        self.h3 = int(self.grid.searchsorted(round(self.d3 * n), side="right"))
        d = 2 * self.grid + 1
        roots = np.empty((self.size, len(d), 2), dtype=np.float32)
        for start in range(0, self.size, 512):
            sl = slice(start, start + 512)
            arg = np.outer(angles[sl], d)
            if eta:
                p = .5 + .5 * (1 - eta) ** d * np.cos(2 * arg)
                roots[sl, :, 0] = np.sqrt(p)
                roots[sl, :, 1] = np.sqrt(1 - p)
            else:
                roots[sl, :, 0] = np.abs(np.cos(arg))
                roots[sl, :, 1] = np.abs(np.sin(arg))
        self.roots = roots.reshape(self.size, -1)
        self.square = np.ascontiguousarray(self.roots[:, ::2] ** 2)
        self.filter = np.ascontiguousarray(self.roots.T ** 2)
        # Floor only the numerical update, even for an inconsistent record.
        np.maximum(self.filter, 1.e-6, out=self.filter)
        self.counts = [None] + [[1] * i for i in range(1, 7)]
        self.level = ((np.arange(self.particles, dtype=np.float32) + .5)
                      / self.particles)
        self.key = n, eta

    def _batch(self, ix, w, rem, q, center, mass, last):
        # The posterior in amplitude already carries the angular Jacobian.
        # Convert the required angular precision into a local query allowance.
        cosine = math.sqrt(max(.015, 1.0 - center * center))
        mass = max(0., min(1., mass))
        scale = cosine * self.size / self.m
        effective = 1.07 * mass * (1. + .48 * mass * mass) * scale
        need = self.quota * scale - q
        if last:
            amount = self.frac3 * (need + 0.48107 * (q - effective))
            end, limit = self.h3, 5
            power, sharp = self.power - 0.03126, self.sharpen - 0.38357
        else:
            amount = self.frac2 * (need + 0.39061 * (q - effective))
            end, limit = self.h2, 6
            power, sharp = self.power, self.sharpen
        if amount <= 0 and mass > 0.204:
            return []
        cdf = (w ** power).cumsum()
        ids = ix[cdf.searchsorted(self.level * cdf[-1])]
        root = self.roots[ids, :2 * end]
        # The two columns per depth are its two Bernoulli square roots.
        # The conditional binary tree carries their products on every prefix.
        chosen = []
        factors = np.ones((1, len(ids)), dtype=np.float32)
        peak = 0
        price = self.start3 if last else self.start2
        for _ in range(limit):
            if rem < self.costs[end - 1]:
                if rem < 1:
                    break
                end = int(self.grid.searchsorted(rem, side="right"))
            proj = factors @ root[:, :2 * end]
            proj *= proj
            total = factors.sum(axis=1)
            energy = proj.sum(0) if chosen else proj[0]
            gain = total @ total - energy[::2] - energy[1::2]
            j = int((gain * price[:end]).argmax())
            cost = self.costs[j]
            if amount < 0.56038 * cost and (chosen or mass > 0.204):
                break
            chosen.append(j)
            peak = max(peak, j)
            amount -= cost
            rem -= cost
            if amount <= 0 or len(chosen) == limit:
                break
            # Normalize only the two likelihood columns used for this split.
            z = root[:, 2 * j:2 * j + 2].T ** sharp
            z *= (z[0] * z[0] + z[1] * z[1]) ** (-0.25133)
            factors = (factors[:, None, :] * z).reshape(-1, self.particles)
            price = self.follow3 if last else self.follow2[peak]
        return chosen

    def _completion(self, ix, w, rem):
        # Exact averaging over both outcomes of a candidate and all
        # outcomes of the probes already selected in this final round.
        take = w > w.max() * 7.5e-05
        ix = ix[take]
        w = w[take]
        if len(ix) > 320:
            cdf = w.cumsum()
            j = cdf.searchsorted(((np.arange(320) + .5) / 320) * cdf[-1])
            ix, h = np.unique(ix[j], return_counts=True)
            w = h.astype(np.float32)
        w /= w.sum()
        centers = np.concatenate((ix + self.m, ix + self.k))
        mask = self.window[ix[None, :] - centers[:, None]]
        score = mask @ w
        mask = mask[score > 0.045 * score.max()]
        p = self.square[ix]
        f = w[None, :]
        peak = 0
        chosen = []
        for _ in range(4):
            if rem < 1:
                break
            weighted = f[:, None, :] * mask
            before = weighted.sum(2)
            yes = weighted @ p
            after = yes.max(1) + (before[:, :, None] - yes).max(1)
            inc = (after - before.max(1)[:, None]).sum(0)
            value = (inc - self.penalty[peak]) * self.priority[peak]
            if rem < self.ids[-1]:
                value = value[:self.grid.searchsorted(rem, side="right")]
            j = int(value.argmax())
            if value[j] <= 0:
                break
            chosen.append(j)
            cost = self.costs[j]
            rem -= cost
            peak = max(1, j, peak)
            if len(chosen) < 4:
                f = np.concatenate((f * p[:, j], f * (1 - p[:, j])))
        return chosen

    def run_trial(self, oracle, target_scale_or_budget, rng):
        n = max(1, int(target_scale_or_budget))
        if oracle.max_depth_cap is not None:
            n = min(n, int(oracle.max_depth_cap))
        budget = max(1, round(n * self.ceiling))
        if oracle.max_query_budget is not None:
            budget = min(budget, int(oracle.max_query_budget))
        eta = float(oracle.eta)
        if n > 1 and self.key != (n, eta):
            self._plan(n, eta)
        if n <= 1 or self.setup > budget:
            p = oracle.measure_batch([0], [budget])[0] / budget
            return math.sqrt(min(1.0, max(0.0, (1.0 - .5 * eta - p)
                                               / max(1.e-15, 1.0 - eta))))
        y = oracle.measure_batch(*self.initial)
        counts = np.asarray(y, dtype=np.float32)
        if n >= 390:
            rough = counts @ self.survey + self.bias[2::5]
            keep = rough > rough.max() - 18.
            good = keep.copy()
            good[1:] |= keep[:-1]
            good[:-1] |= keep[1:]
            cells = (5 * np.flatnonzero(good)[:, None] + self.offset).ravel()
            logw = self.detail[cells] @ counts + self.bias[cells]
            logw -= logw.max()
            active = logw > -14.5
            ix = cells[active]
            w = np.exp(logw[active])
        else:
            logw = counts @ self.logit + self.bias
            logw -= logw.max()
            ix = np.flatnonzero(logw > -14.5)
            w = np.exp(logw[ix])
        q = self.setup
        for stage in range(2, 5):
            if stage != 4:
                center, mass, tail = _interval(
                    w, ix, self.size, self.m, self.k, self.blend, False)
            if q >= budget or (stage != 4 and mass >= self.stop and tail >= self.guard):
                break
            if stage == 4:
                chosen = self._completion(ix, w, budget - q)
            else:
                chosen = self._batch(ix, w, budget - q, q, center, mass, stage == 3)
            if not chosen:
                if stage == 4:
                    break
                continue
            ds = [self.ids[j] for j in chosen]
            y = oracle.measure_batch(ds, self.counts[len(ds)])
            for j, d, outcome in zip(chosen, ds, y):
                w *= self.filter[2 * j + (0 if outcome else 1), ix]
                q += max(1, d)
            peak = w.max()
            keep = w > peak * 3.e-7
            ix = ix[keep]
            w = w[keep] / peak
        return float(_interval(w, ix, self.size, self.read_m, self.read_k,
                               self.read_mix)[0])
