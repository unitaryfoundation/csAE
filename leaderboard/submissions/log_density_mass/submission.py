"""One-round QAE using log-depth sampling and posterior interval coverage.

OpenAI Codex designed and tested the algorithm for this participant.
The model and query convention follow the csAE challenge and F. Labib,
"Quantum amplitude estimation beyond power-of-two schedules" (arXiv:2609.02715).
The depth allocation and two-radius decision rule are implemented here.
"""

import math
from typing import Sequence

import numpy as np

from leaderboard.schema_and_api import NonAdaptiveAESubmission


class LogDensityMassAE(NonAdaptiveAESubmission):
    """Spend one shot per log-depth quantile, merging equal integer depths."""

    name = "Log-density QAE with two posterior windows"
    track = "non-adaptive"

    def __init__(self):
        # Only schedule-dependent state is cached. No outcomes survive a call.
        self.schedules = {}
        self.table_key = None
        self.table = None

    def get_schedule(self, scale_nmax: int) -> tuple[Sequence[int], Sequence[int]]:
        cap = int(scale_nmax)
        if cap < 0:
            raise ValueError("The depth cap must be nonnegative.")
        if cap == 0:
            return (0,), (1,)
        if cap in self.schedules:
            return self.schedules[cap]

        # Invert F(x) = integral_0^x (8 + t/2 + 8 exp(-2t)) dt.
        # x is log((2*cap+1)/(2*n+1)) before rounding to integer depth.
        # F' >= 8, and the first quantile (j=0) is exactly at the cap.
        multiplicities = {}
        j = 0
        while True:
            x = j / 16.0
            for _ in range(8):
                e = math.exp(-2.0 * x)
                x -= (8.0 * x + 0.25 * x * x + 4.0 * (1.0 - e) - j) / (8.0 + 0.5 * x + 8.0 * e)
            n = math.floor((cap + 0.5) * math.exp(-x))
            if n < 1:
                break
            multiplicities[n] = multiplicities.get(n, 0) + 1
            j += 1

        depths = tuple(sorted(multiplicities))
        shots = tuple(multiplicities[n] for n in depths)
        self.schedules[cap] = (depths, shots)
        return depths, shots

    @staticmethod
    def quadrature(bins, max_odd):
        # Windows are equally spaced in amplitude. Near a = 1, a single
        # amplitude cell can span many periods of the deepest circuit.
        # Split those cells in angle, preserving a uniform prior in amplitude.
        edge = np.arcsin(np.arange(bins + 1, dtype=np.float64) / bins)
        count = np.maximum(1, np.ceil(max_odd * np.diff(edge) / 0.38).astype(int))
        cut = np.r_[0, np.cumsum(count)]
        parent = np.repeat(np.arange(bins), count)
        j = np.arange(cut[-1]) - cut[parent]
        angle = edge[parent] + (j / count[parent]) * np.diff(edge)[parent]
        left = np.where(j == 0, parent / bins, np.sin(angle))
        bounds = np.r_[left, 1.0]
        amplitude = 0.5 * (bounds[1:] + bounds[:-1])
        return cut, amplitude, np.log(bins * np.diff(bounds))

    def likelihood_table(self, depths, shots):
        key = (tuple(depths), tuple(shots))
        if key != self.table_key:
            cost = sum(max(1, int(d)) * int(k) for d, k in zip(depths, shots))
            # Eight amplitude bins span a total width near 2*2.2 / cost.
            bins = max(32, math.ceil(8 * cost / 4.4))
            odd = 2.0 * np.asarray(depths) + 1.0
            cut, amplitude, log_weight = self.quadrature(bins, np.max(odd))
            phase = np.outer(odd, np.arcsin(amplitude))
            np.cos(phase, out=phase)
            np.square(phase, out=phase)
            np.clip(phase, 1e-12, 1.0 - 1e-12, out=phase)
            miss = np.log1p(-phase)
            offset = np.einsum("i,ij->j", np.asarray(shots, dtype=np.float64), miss)
            np.log(phase, out=phase)
            phase -= miss
            self.table = (offset + log_weight, phase, cut, amplitude)
            self.table_key = key
        return self.table

    @staticmethod
    def read_batch(observed, offset, log_odds, cut, amplitude):
        # Work in log space until each row has been shifted by its peak.
        ll = np.einsum("ij,jk->ik", observed, log_odds)
        ll += offset
        ll -= np.max(ll, axis=1, keepdims=True)
        ll[ll < -36.0] = -np.inf
        np.exp(ll, out=ll)
        nrows, bins = len(ll), len(cut) - 1
        # Four virtual zero-mass cells on either side allow the larger
        # window to cross the boundary. Candidate centers run from 4 to bins-4.
        prefix = np.empty((nrows, bins + 9), dtype=np.float64)
        prefix[:, :5] = 0.0
        np.take(np.cumsum(ll, axis=1), cut[1:] - 1, axis=1, out=prefix[:, 5:-4])
        prefix[:, -4:] = prefix[:, -5:-4]
        # Add the mass within four cells to 0.7 times that within eight.
        utility = prefix[:, 12:-4] - prefix[:, 4:-12]
        utility += 0.7 * (prefix[:, 16:] - prefix[:, :-16])
        index = np.argmax(utility, axis=1)
        row = np.arange(nrows)
        last = utility.shape[1] - 1
        peak = utility[row, index]
        left = utility[row, np.maximum(0, index - 1)]
        right = utility[row, np.minimum(last, index + 1)]
        curvature = np.maximum(1e-16, 2.0 * peak - left - right)
        shift = np.clip(0.5 * (right - left) / curvature, -0.5, 0.5)
        answer = (index + 4.0 + shift) / bins

        # Interpolation is poorly conditioned on a flat top or when the
        # outer window hits an endpoint. Use the inner conditional mean.
        flat = (curvature < 0.001 * peak) | (index <= 4) | (index >= last - 4)
        for r in np.flatnonzero(flat):
            i = index[r]
            region = slice(cut[i], cut[i + 8])
            mass = ll[r, region]
            total = np.sum(mass)
            if total > 0.0:
                answer[r] = np.dot(mass, amplitude[region]) / total
        return answer

    def estimate(
        self,
        depths: Sequence[int],
        shots: Sequence[int],
        counts: np.ndarray,
    ) -> np.ndarray | float:
        table = self.likelihood_table(depths, shots)
        data = np.asarray(counts, dtype=np.float64)
        single = data.ndim == 1
        if single:
            data = data[None, :]
        if data.ndim != 2 or data.shape[1] != len(depths):
            raise ValueError("Expected one count per depth and trial.")
        answer = np.empty(data.shape[0], dtype=np.float64)
        for start in range(0, len(answer), 12):
            block = data[start : start + 12]
            answer[start : start + len(block)] = self.read_batch(block, *table)
        return float(answer[0]) if single else answer
