"""Sequential estimation of a = sin(theta) with an adaptive angular grid.

One Bernoulli observation costs max(1, n) queries at depth n. A cheap
disambiguation step takes priority if a distant periodic alias survives.
"""

import math

import numpy as np
from numba import njit

from leaderboard.schema_and_api import AdaptiveAESubmission


@njit
def _initial():
    # A uniform prior in amplitude gives density cos(theta) on [0, pi/2].
    size = 224
    left = 0.0
    step = (math.pi / 2) / size
    p = np.empty(size)
    workspace = np.empty(size)
    total = 0.0
    for j in range(size):
        p[j] = math.cos((j + 0.5) * step)
        total += p[j]
    p /= total
    return left, step, p, workspace


@njit
def _quantile(p, probability):
    """Return a continuous cell coordinate by interpolating the CDF."""
    prior = 0.0
    for j in range(len(p)):
        mass = prior + p[j]
        if mass >= probability and p[j] > 0:
            return j + (probability - prior) / p[j]
        prior = mass
    return float(len(p))


@njit
def _update(p, workspace, left, step, depth, hit):
    # Twice the likelihood is 1 +/- cos((4n+2)*theta). Walk its phase
    # by a fixed rotation to avoid evaluating a trig function per cell.
    size = len(p)
    freq = 4 * depth + 2
    phase = freq * (left + 0.5 * step)
    c, s = math.cos(phase), math.sin(phase)
    dc, ds = math.cos(freq * step), math.sin(freq * step)
    sign = 2 * hit - 1
    mass = 0.0
    for j in range(size):
        p[j] *= max(0.0, 1 + sign * c)
        mass += p[j]
        c, s = c * dc - s * ds, s * dc + c * ds
    if mass <= 0.0:
        # Numerical fallback for a null likelihood on the entire grid.
        p[:] = 1.0 / size
        return left, step
    factor = 1.0 / mass
    for j in range(size):
        p[j] *= factor

    # Retain three extra cells on either side of the 99.92% core.
    lo = max(_quantile(p, 0.0004) - 3, 0.0)
    hi = min(_quantile(p, 0.9996) + 3, float(size))
    if hi - lo < size * 0.68:
        width = (hi - lo) / size
        mass = 0.0
        for j in range(size):
            x = lo + width * (j + 0.5) - 0.5
            a = int(math.floor(x))
            f = x - a
            if 1 <= a < size - 2:
                # Cubic interpolation in the interior, clipped at zero.
                v0, v1, v2, v3 = p[a - 1], p[a], p[a + 1], p[a + 2]
                quadratic = 2 * v0 - 5 * v1 + 4 * v2 - v3
                cubic = 3 * (v1 - v2) + v3 - v0
                value = v1 + 0.5 * f * (v2 - v0 + f * (quadratic + f * cubic))
                workspace[j] = max(0.0, value)
            elif a < 0:
                workspace[j] = p[0]
            elif a >= size - 1:
                workspace[j] = p[-1]
            else:
                workspace[j] = (1 - f) * p[a] + f * p[a + 1]
            mass += workspace[j]
        if mass > 0.0:
            for j in range(size):
                p[j] = workspace[j] / mass
            left += lo * step
            step *= width
    return left, step


@njit
def _early_depth(p, left, step, mean, cap):
    """Maximize expected angular variance reduction per query."""
    best = -1.0
    choice = 0
    for n in range(min(cap, 9) + 1):
        freq = 4 * n + 2
        phase = freq * (left + 0.5 * step)
        c, s = math.cos(phase), math.sin(phase)
        dc, ds = math.cos(freq * step), math.sin(freq * step)
        expected = 0.0
        covariance = 0.0
        for j in range(len(p)):
            value = p[j] * c
            expected += value
            covariance += value * (left + (j + 0.5) * step - mean)
            c, s = c * dc - s * ds, s * dc + c * ds
        variance = max(1e-14, 1 - expected * expected)
        score = covariance * covariance / (variance * max(n, 1))
        if score > best:
            choice, best = n, score
    return choice


@njit
def _disambiguate(x, y, sigma, cap):
    """Pick a probe separating the central mass from a distant fringe."""
    gap = abs(x - y)
    limit = min(cap, max(4, int(1.8 / gap)))
    stride = max(1, limit // 50)
    best = -1.0
    choice = 0
    for n in range(0, limit + 1, stride):
        freq = 4 * n + 2
        # Approximate both locations by bumps of the same width.
        blurred = math.exp(-0.5 * (freq * sigma) ** 2)
        a = 0.5 + 0.5 * blurred * math.cos(freq * x)
        b = 0.5 + 0.5 * blurred * math.cos(freq * y)
        # Directional Bernoulli KL divergence per query.
        score = a * math.log(max(a, 1e-14) / max(b, 1e-14))
        score += (1 - a) * math.log(max(1 - a, 1e-14) / max(1 - b, 1e-14))
        score /= max(n, 1)
        if score > best:
            choice, best = n, score
    return choice


@njit
def _local_depth(center, sigma, ideal, alpha, cap):
    # For large n, rank nearby integer depths by a damped information
    # proxy. The sine factor favors steep parts of the response curve.
    guess = min(ideal, cap)
    radius = min(24, int(0.42 * guess) + 3)
    low_n = max(1, int(guess) - radius)
    high_n = min(cap, int(guess) + radius)
    phase = (4 * low_n + 2) * center
    c, s = math.cos(phase), math.sin(phase)
    dc, ds = math.cos(4 * center), math.sin(4 * center)
    scale = sigma / alpha
    choice = low_n
    best = -1.0
    for n in range(low_n, high_n + 1):
        d = 2 * n + 1
        z = d * scale
        damp = math.exp(-0.5 * z * z)
        score = (d * d / n) * s * s * damp / max(1e-14, 1 - c * c * damp)
        if score > best:
            choice, best = n, score
        c, s = c * dc - s * ds, s * dc + c * ds
    return choice


@njit
def _steer(p, left, step, cap):
    size = len(p)
    mean_cell = 0.0
    for j in range(size):
        mean_cell += j * p[j]
    mean = left + (mean_cell + 0.5) * step
    tail = 0.025
    low = left + step * _quantile(p, tail)
    high = left + step * _quantile(p, 1.0 - tail)
    a_low, a_high = math.sin(low), math.sin(high)
    estimate = 0.4 * (a_low + a_high) + 0.2 * math.sin(mean)
    target_width = 0.56 / cap
    if a_high - a_low <= target_width:
        return -1, estimate

    # Use a normal-equivalent angular width only for depth selection.
    # Likelihood updates keep the full, possibly multimodal grid.
    center = 0.5 * (low + high)
    sigma = max(1e-12, (high - low) / 3.92)
    threshold = 6.5 * sigma
    if step * size > 1.25 * threshold:
        ql = left + step * _quantile(p, 0.0004)
        qr = left + step * _quantile(p, 0.9996)
        fringe = ql if center - ql > qr - center else qr
        if abs(center - fringe) > threshold:
            q1 = _quantile(p, 0.15865525)
            q2 = _quantile(p, 0.84134475)
            midpoint = left + 0.5 * step * (q1 + q2)
            if abs(midpoint - fringe) > 1e-12:
                return _disambiguate(midpoint, fringe, sigma, cap), estimate

    # Target a nearly constant phase spread, with a slightly deeper
    # probe when a single measurement could finish the trial.
    alpha = 0.335
    if (a_high - a_low) / target_width < 1.32:
        alpha *= 1.18
    ideal = 0.5 * (alpha / sigma - 1.0)
    if ideal < 4:
        return _early_depth(p, left, step, mean, cap), estimate
    return _local_depth(center, sigma, ideal, alpha, cap), estimate


class CurveRisk(AdaptiveAESubmission):
    """Deterministic conditional on measurement outcomes."""

    name = "Posterior interval steering with remote fringe discrimination"
    track = "adaptive-variable"

    def run_trial(self, oracle, target_scale_or_budget, rng):
        cap = int(target_scale_or_budget)
        left, step, p, workspace = _initial()
        remaining = 18 * cap
        for turn in range(151):
            depth, estimate = _steer(p, left, step, cap)
            cost = max(1, depth)
            if depth < 0 or cost > remaining or turn == 150:
                return float(estimate)
            hit = oracle.measure(int(depth), 1)
            remaining -= cost
            left, step = _update(p, workspace, left, step, depth, hit)
