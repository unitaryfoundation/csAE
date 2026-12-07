"""PV-ReSteer4R: Posterior-Variance Re-Steered 4-Round Semi-Adaptive QAE.

A 4-round parallel batch Quantum Amplitude Estimation algorithm (`oracle.measure_batch`)
combining four ingredients:
1. Round 1 (Compact Bootstrap): A top-down geometric Grover ladder (r=1.48) up to
   round(nmax / 1.55^2) with a lean top-rung shot tuple (2, 2, 2, 2, 1) and a small
   shallow-depth floor, evaluated on a cached trigonometric grid with uniform-in-a
   prior p(theta) proportional to cos(theta).
2. Round 2 (Adaptive Mid-High Bridge): A single steered rung near round(nmax / 1.55)
   that drops from 2 opposite-slope quadrature shots to 1 shot when the Round-1
   posterior log-likelihood gap is clean (Delta_ell >= 6.5), paired with conditional
   cost-weighted Bhattacharyya rival-killer shots in the same batch.
3. Rounds 3 & 4 (Two-Stage Posterior-Variance Re-Steered Top Payoff): Uses the
   observed local Bayesian posterior variance of a = sin(theta) (floored and capped
   against Fisher variance) to target uniform amplitude precision sigma_a* = 0.116 / nmax.
   Round 3 executes the front-loaded first stage (60% of remaining Fisher demand) at
   quadrature; Round 4 updates the active multi-resolution posterior and re-steers the
   remaining shot(s) onto the complementary opposite slope, skipping Round 4 when
   precision and mode separation are already met.
4. Readout: Exact 41-point local Bayesian posterior centroid over the winning basin.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from leaderboard.schema_and_api import AdaptiveAESubmission, QuantumAEOracle


def _shot_cost(depth: int) -> int:
    return 1 if depth == 0 else int(depth)


def _topdown_ladder(n_top: int, ratio: float) -> List[int]:
    """Top-down geometric depth ladder anchored at n_top and including 0."""
    rungs: List[int] = []
    x = float(max(0, int(n_top)))
    while int(round(x)) >= 1:
        val = int(round(x))
        if not rungs or val != rungs[-1]:
            rungs.append(val)
        x /= ratio
    rungs.append(0)
    return sorted(set(rungs))


def _merge_depths(depths: Sequence[int], shots: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Aggregate shots at identical Grover depths while preserving insertion order."""
    merged: Dict[int, int] = {}
    order: List[int] = []
    for d, s in zip(depths, shots):
        di, si = int(d), int(s)
        if si <= 0:
            continue
        if di not in merged:
            merged[di] = si
            order.append(di)
        else:
            merged[di] += si
    return order, [merged[d] for d in order]


def _fit_budget(
    depths: List[int],
    shots: List[int],
    remaining_budget: Optional[int],
) -> Tuple[List[int], List[int]]:
    """Trim a batch only if an explicit finite query budget cap is enforced."""
    if remaining_budget is None:
        return depths, shots
    rem = int(remaining_budget)
    if rem <= 0:
        return [], []
    out_d: List[int] = []
    out_s: List[int] = []
    for d, s in zip(depths, shots):
        unit = _shot_cost(d)
        max_s = min(int(s), rem // unit)
        if max_s > 0:
            out_d.append(int(d))
            out_s.append(max_s)
            rem -= max_s * unit
        if rem <= 0:
            break
    return out_d, out_s


def _bhattacharyya_vec(
    th_a: float,
    th_b: float,
    d_odd: np.ndarray,
    eta: float = 0.0,
) -> np.ndarray:
    """Chernoff-Bhattacharyya exponent between two angle hypotheses across candidate depths."""
    p1 = np.cos(th_a * d_odd) ** 2
    p2 = np.cos(th_b * d_odd) ** 2
    if eta > 0.0:
        vis = (1.0 - eta) ** d_odd
        p1 = vis * p1 + 0.5 * (1.0 - vis)
        p2 = vis * p2 + 0.5 * (1.0 - vis)
    np.clip(p1, 1e-12, 1.0 - 1e-12, out=p1)
    np.clip(p2, 1e-12, 1.0 - 1e-12, out=p2)
    bc = np.sqrt(p1 * p2) + np.sqrt((1.0 - p1) * (1.0 - p2))
    np.clip(bc, 1e-12, 1.0, out=bc)
    return -np.log(bc)


def _eval_exact_logpost(
    grid: np.ndarray,
    d_odd: np.ndarray,
    k_arr: np.ndarray,
    mk_arr: np.ndarray,
    eta: float = 0.0,
) -> np.ndarray:
    """Exact cumulative log-posterior with uniform-in-amplitude prior p(theta) ~ cos(theta)."""
    p = np.cos(np.outer(d_odd, grid))
    p *= p
    if eta > 0.0:
        vis = ((1.0 - eta) ** d_odd)[:, None]
        p = vis * p + 0.5 * (1.0 - vis)
    np.clip(p, 1e-12, 1.0 - 1e-12, out=p)
    ll = k_arr @ np.log(p) + mk_arr @ np.log1p(-p)
    ll += np.log(np.maximum(np.cos(grid), 1e-12))
    return ll


def _refine_active_grid(
    prev_grid: np.ndarray,
    prev_ll: np.ndarray,
    d_odd: np.ndarray,
    k_arr: np.ndarray,
    mk_arr: np.ndarray,
    cur_max_d: int,
    *,
    eta: float = 0.0,
    ll_keep: float = 19.0,
    pts_per_basin: float = 11.0,
    max_pts: int = 640,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide all active posterior intervals within ll_keep nats of the global peak."""
    ll_max = float(np.max(prev_ll))
    act = np.flatnonzero(prev_ll >= ll_max - ll_keep)
    if len(act) == 0:
        act = np.array([int(np.argmax(prev_ll))], dtype=np.int64)

    n_old = len(prev_grid)
    if len(act) > 1:
        breaks = np.flatnonzero((act[1:] - act[:-1]) > 2)
        if len(breaks) > 0:
            starts = np.concatenate(([act[0]], act[breaks + 1]))
            ends = np.concatenate((act[breaks], [act[-1]]))
        else:
            starts = act[:1]
            ends = act[-1:]
    else:
        starts = act[:1]
        ends = act[-1:]

    step_req = (0.5 * math.pi / (2.0 * max(1, cur_max_d) + 1.0)) / pts_per_basin
    old_step = float(prev_grid[1] - prev_grid[0]) if n_old > 1 else step_req
    step_use = min(old_step, step_req)

    intervals: List[Tuple[float, float]] = []
    for s_i, e_i in zip(starts, ends):
        a = float(prev_grid[max(0, int(s_i) - 2)])
        b = float(prev_grid[min(n_old - 1, int(e_i) + 2)])
        if b - a < 2.0 * old_step:
            a = max(1e-7, a - old_step)
            b = min(0.5 * math.pi - 1e-7, b + old_step)
        if intervals and a <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
        else:
            intervals.append((a, b))

    tot_len = sum(b - a for a, b in intervals)
    step_use = max(step_use, tot_len / float(max_pts))

    if len(intervals) == 1:
        a, b = intervals[0]
        m = max(16, int(math.ceil((b - a) / step_use)))
        h = (b - a) / float(m)
        grid = a + (np.arange(m, dtype=np.float64) + 0.5) * h
        dw = np.full(m, h, dtype=np.float64)
    else:
        grids: List[np.ndarray] = []
        dws: List[np.ndarray] = []
        for a, b in intervals:
            m = max(12, int(math.ceil((b - a) / step_use)))
            h = (b - a) / float(m)
            grids.append(a + (np.arange(m, dtype=np.float64) + 0.5) * h)
            dws.append(np.full(m, h, dtype=np.float64))
        grid = np.concatenate(grids)
        dw = np.concatenate(dws)

    ll = _eval_exact_logpost(grid, d_odd, k_arr, mk_arr, eta=eta)
    return grid, dw, ll


def _posterior_summary(
    theta: np.ndarray,
    dw: np.ndarray,
    ll: np.ndarray,
    cur_max_d: int,
) -> Dict[str, float]:
    """Extract primary basin centroid, local amplitude variance, and top two outside-basin rivals."""
    ib = int(np.argmax(ll))
    ll_max = float(ll[ib])
    th_map = float(theta[ib])
    w_b = 0.72 * math.pi / (2.0 * (2.0 * max(1, cur_max_d) + 1.0))

    loc = np.abs(theta - th_map) <= w_b
    w_loc = np.exp(ll[loc] - ll_max) * dw[loc]
    w_loc_sum = float(np.sum(w_loc))
    if w_loc_sum <= 1e-300:
        th_cent = th_map
        var_a_loc = (math.cos(th_map) * w_b * 0.5) ** 2
    else:
        th_loc = theta[loc]
        th_cent = float(np.dot(w_loc, th_loc) / w_loc_sum)
        a_loc = np.sin(th_loc)
        a_mean_loc = float(np.dot(w_loc, a_loc) / w_loc_sum)
        var_a_loc = max(1e-18, float(np.dot(w_loc, (a_loc - a_mean_loc) ** 2) / w_loc_sum))

    m1 = ~loc
    if not np.any(m1):
        return {
            "th_cent": th_cent,
            "th_map": th_map,
            "th_r1": th_map,
            "gap1": 50.0,
            "th_r2": th_map,
            "gap2": 50.0,
            "var_a_loc": var_a_loc,
        }
    idx1 = np.flatnonzero(m1)
    ir1 = int(idx1[int(np.argmax(ll[idx1]))])
    gap1 = ll_max - float(ll[ir1])
    th_r1 = float(theta[ir1])

    m2 = m1 & (np.abs(theta - th_r1) > w_b)
    if not np.any(m2):
        th_r2, gap2 = th_r1, 50.0
    else:
        idx2 = np.flatnonzero(m2)
        ir2 = int(idx2[int(np.argmax(ll[idx2]))])
        gap2 = ll_max - float(ll[ir2])
        th_r2 = float(theta[ir2])

    return {
        "th_cent": th_cent,
        "th_map": th_map,
        "th_r1": th_r1,
        "gap1": gap1,
        "th_r2": th_r2,
        "gap2": gap2,
        "var_a_loc": var_a_loc,
    }


def _add_steered_rung(
    raw_d: List[int],
    raw_s: List[int],
    nom_d: int,
    ns: int,
    lo_min: int,
    nmax: int,
    ps: Dict[str, float],
    *,
    win_frac: float = 0.15,
    sym_window: bool = False,
    phi0_frac: float = 0.23,
    rival_weight: float = 0.85,
    min_sep_frac: float = 0.05,
    depth_bias: float = 0.08,
    eta: float = 0.0,
) -> None:
    """Append `ns` quadrature-steered, rival-aware depths around `nom_d`."""
    nom_clamped = min(nmax, max(1, int(nom_d)))
    lo_clamped = min(nom_clamped, max(1, int(lo_min)))
    if sym_window:
        hw = max(2, int(round(nom_clamped * 0.5 * win_frac)))
        lo_d = max(lo_clamped, nom_clamped - hw)
        hi_d = min(nmax, nom_clamped + hw)
    else:
        lo_d = max(lo_clamped, int(round(nom_clamped * (1.0 - win_frac))))
        hi_d = min(nmax, nom_clamped)
    if hi_d < lo_d:
        lo_d = hi_d = nom_clamped

    cand_n = np.arange(lo_d, hi_d + 1, dtype=np.int64)
    cand_d = 2.0 * cand_n.astype(np.float64) + 1.0

    th_est = ps["th_cent"]
    w_r1 = math.exp(-min(max(ps["gap1"], 0.0), 20.0) / 3.0)
    w_r2 = 0.5 * math.exp(-min(max(ps["gap2"], 0.0), 20.0) / 3.0)
    if w_r1 > 1e-4:
        e1 = _bhattacharyya_vec(th_est, ps["th_r1"], cand_d, eta=eta)
        e2 = _bhattacharyya_vec(th_est, ps["th_r2"], cand_d, eta=eta)
        e_tot = rival_weight * (w_r1 * e1 + w_r2 * e2)
    else:
        e_tot = np.zeros_like(cand_d)

    if depth_bias > 0.0 and hi_d > lo_d:
        e_tot = e_tot + depth_bias * (cand_n.astype(np.float64) - float(lo_d)) / float(hi_d - lo_d)

    psi = 2.0 * th_est * cand_d
    phi0 = phi0_frac * math.pi
    if ns == 1:
        sc = np.abs(np.sin(psi)) + e_tot
        raw_d.append(int(cand_n[int(np.argmax(sc))]))
        raw_s.append(1)
        return

    if ns == 2:
        targets: List[Optional[float]] = [2.0 * phi0, -2.0 * phi0]
    elif ns == 3:
        targets = [2.0 * phi0, -2.0 * phi0, None]
    else:
        targets = []
        for i in range(ns):
            sgn = 1.0 if (i % 2 == 0) else -1.0
            targets.append(sgn * (2.0 * phi0 + 0.05 * math.pi * ((i // 2) % 2)))

    min_sep = int(round(min_sep_frac * nom_clamped))
    picked: List[int] = []
    pen = np.zeros_like(cand_d)
    for k_t, tgt in enumerate(targets):
        sc = (np.abs(np.sin(psi)) if tgt is None else np.cos(psi - tgt)) + e_tot - pen
        if min_sep > 0 and k_t == 1 and picked:
            too_close = np.abs(cand_n - picked[0]) < min_sep
            if not np.all(too_close):
                sc = np.where(too_close, sc - 0.40, sc)
        idx = int(np.argmax(sc))
        n_pick = int(cand_n[idx])
        picked.append(n_pick)
        raw_d.append(n_pick)
        raw_s.append(1)
        pen[idx] += 0.10


def _add_tiebreaker_shots(
    raw_d: List[int],
    raw_s: List[int],
    hi_k: int,
    ps: Dict[str, float],
    thresh_1: float,
    thresh_2: float,
    *,
    eta: float = 0.0,
    cost_exp: float = 0.65,
    eps_reg: float = 0.03,
) -> None:
    """Append 1-2 cost-weighted regularized Bhattacharyya rival-killer shots when gap1 < thresh_1."""
    if ps["gap1"] >= thresh_1:
        return
    hi_k = max(1, int(hi_k))
    if hi_k <= 160:
        cand_kn = np.arange(1, hi_k + 1, dtype=np.int64)
    else:
        mid = hi_k // 2
        step_l = max(1, mid // 64)
        step_h = max(1, (hi_k - mid) // 96)
        cand_kn = np.concatenate(
            (
                np.arange(1, mid, step_l, dtype=np.int64),
                np.arange(mid, hi_k + 1, step_h, dtype=np.int64),
            )
        )
    cand_kd = 2.0 * cand_kn.astype(np.float64) + 1.0
    th1, th2, th3 = ps["th_cent"], ps["th_r1"], ps["th_r2"]

    def _bc_reg(ta: float, tb: float) -> np.ndarray:
        c1 = np.cos(ta * cand_kd) ** 2
        c2 = np.cos(tb * cand_kd) ** 2
        if eta > 0.0:
            vis = (1.0 - eta) ** cand_kd
            c1 = vis * c1 + 0.5 * (1.0 - vis)
            c2 = vis * c2 + 0.5 * (1.0 - vis)
        scale = 1.0 - 2.0 * eps_reg
        p1 = eps_reg + scale * c1
        p2 = eps_reg + scale * c2
        bc = np.sqrt(p1 * p2) + np.sqrt((1.0 - p1) * (1.0 - p2))
        np.clip(bc, 1e-12, 1.0, out=bc)
        return -np.log(bc)

    e1 = _bc_reg(th1, th2)
    e2 = _bc_reg(th1, th3)
    denom = cand_kn.astype(np.float64) ** cost_exp
    w2 = 0.35 * math.exp(-max(0.0, ps["gap2"] - ps["gap1"]) / 2.5)
    eff1 = (e1 + w2 * e2) / denom
    idx1 = int(np.argmax(eff1))
    raw_d.append(int(cand_kn[idx1]))
    raw_s.append(1)

    if ps["gap1"] < thresh_2 and len(cand_kn) > 3:
        eff2 = (0.65 * e1 + 0.70 * e2) / denom
        lo_m = max(0, idx1 - 2)
        hi_m = min(len(eff2), idx1 + 3)
        eff2[lo_m:hi_m] = -1e9
        if float(np.max(eff2)) > 0.0:
            raw_d.append(int(cand_kn[int(np.argmax(eff2))]))
            raw_s.append(1)


class PVReSteer4RSubmission(AdaptiveAESubmission):
    """Posterior-Variance Re-Steered 4-Round Semi-Adaptive QAE."""

    name = "PV-ReSteer4R (Posterior-Variance Re-Steered 4-Round QAE)"
    track = "semi-adaptive"

    def __init__(
        self,
        r: float = 1.55,
        r1_r: float = 1.48,
        r1_top_tuple: Tuple[int, ...] = (2, 2, 2, 2, 1),
        r1_slope: float = 0.55,
        sh_r2: int = 2,
        r2_lean_clean_gap: float = 6.5,
        sigma_a_coeff: float = 0.116,
        fisher_floor_alpha: float = 0.75,
        var_cap_mult: float = 2.0,
        r3_front_frac: float = 0.60,
        max_top_shots: int = 4,
        max_r4_shots: int = 2,
        win_frac: float = 0.15,
        min_sep_frac: float = 0.05,
        depth_bias: float = 0.08,
        tau_r2: float = 5.8,
        tau_r2_2: float = 2.6,
        tau_r3: float = 5.5,
        tau_r3_2: float = 2.5,
        tau_r4: float = 5.5,
        tau_r4_2: float = 2.5,
        tb_cost_exp: float = 0.65,
        cos_floor: float = 0.20,
    ) -> None:
        self.r = float(r)
        self.r1_r = float(r1_r)
        self.r1_top_tuple = tuple(int(x) for x in r1_top_tuple)
        self.r1_slope = float(r1_slope)
        self.sh_r2 = int(sh_r2)
        self.r2_lean_clean_gap = float(r2_lean_clean_gap)
        self.sigma_a_coeff = float(sigma_a_coeff)
        self.fisher_floor_alpha = float(fisher_floor_alpha)
        self.var_cap_mult = float(var_cap_mult)
        self.r3_front_frac = float(r3_front_frac)
        self.max_top_shots = int(max_top_shots)
        self.max_r4_shots = int(max_r4_shots)
        self.win_frac = float(win_frac)
        self.min_sep_frac = float(min_sep_frac)
        self.depth_bias = float(depth_bias)
        self.tau_r2 = float(tau_r2)
        self.tau_r2_2 = float(tau_r2_2)
        self.tau_r3 = float(tau_r3)
        self.tau_r3_2 = float(tau_r3_2)
        self.tau_r4 = float(tau_r4)
        self.tau_r4_2 = float(tau_r4_2)
        self.tb_cost_exp = float(tb_cost_exp)
        self.cos_floor = float(cos_floor)
        self._r1_cache: Dict[Tuple[int, float], Dict[str, Any]] = {}

    def _get_r1_data(self, nmax: int, eta: float) -> Dict[str, Any]:
        """Precompute Round-1 schedule and exact trigonometric log-likelihood tables."""
        key = (int(nmax), round(float(eta), 10))
        cached = self._r1_cache.get(key)
        if cached is not None:
            return cached

        n_r2 = min(nmax, max(1, int(round(float(nmax) / self.r))))
        n1_cap = min(n_r2, max(1, int(round(float(n_r2) / self.r))))
        r1_d = _topdown_ladder(n1_cap, self.r1_r)
        L1 = len(r1_d)
        nt = len(self.r1_top_tuple)
        r1_s: List[int] = []
        for i, d_v in enumerate(r1_d):
            from_top = L1 - 1 - i
            if from_top < nt:
                sv = self.r1_top_tuple[nt - 1 - from_top]
            else:
                sv = max(
                    self.r1_top_tuple[0],
                    int(round(self.r1_top_tuple[0] + self.r1_slope * (from_top - (nt - 1)))),
                )
            if d_v == 0:
                sv = max(sv, 8)
            elif d_v == 1:
                sv = max(sv, 7)
            elif d_v == 2:
                sv = max(sv, 6)
            elif d_v == 3:
                sv = max(sv, 5)
            r1_s.append(sv)

        cur_max_d = max(r1_d)
        step1 = (0.5 * math.pi / (2.0 * max(1, cur_max_d) + 1.0)) / 9.0
        g1 = max(256, int(math.ceil(0.5 * math.pi / step1)))
        h1 = (0.5 * math.pi) / float(g1)
        theta1 = (np.arange(g1, dtype=np.float64) + 0.5) * h1
        dw1 = np.full(g1, h1, dtype=np.float64)

        d_odd1 = 2.0 * np.asarray(r1_d, dtype=np.float64) + 1.0
        s1_f = np.asarray(r1_s, dtype=np.float64)
        p1 = np.cos(np.outer(d_odd1, theta1)) ** 2
        if eta > 0.0:
            vis = ((1.0 - eta) ** d_odd1)[:, None]
            p1 = vis * p1 + 0.5 * (1.0 - vis)
        np.clip(p1, 1e-12, 1.0 - 1e-12, out=p1)
        lp1 = np.log(p1)
        l1mp1 = np.log1p(-p1)
        logit1 = np.ascontiguousarray(lp1 - l1mp1)
        const1 = s1_f @ l1mp1 + np.log(np.maximum(np.cos(theta1), 1e-12))

        out = {
            "r1_d": r1_d,
            "r1_s": r1_s,
            "theta1": theta1,
            "dw1": dw1,
            "logit1": logit1,
            "const1": const1,
            "cur_max_d1": cur_max_d,
            "n_r2": n_r2,
        }
        self._r1_cache[key] = out
        return out

    def _effective_i_cur(
        self,
        hist_map: Dict[int, List[int]],
        ps: Dict[str, float],
        cos_th: float,
        eta: float,
    ) -> float:
        """Effective theta Fisher information blending observed local posterior variance with Fisher info."""
        i_fish = 0.0
        for d_v, (s_v, _) in hist_map.items():
            dd = 2.0 * d_v + 1.0
            vis2 = ((1.0 - eta) ** (2.0 * dd)) if eta > 0.0 else 1.0
            i_fish += 4.0 * s_v * dd * dd * vis2
        var_a_fish = (cos_th * cos_th) / max(i_fish, 1.0)
        var_a_eff = max(ps["var_a_loc"], self.fisher_floor_alpha * var_a_fish)
        if self.var_cap_mult > 0.0:
            var_a_eff = min(var_a_eff, self.var_cap_mult * var_a_fish)
        return (cos_th * cos_th) / max(var_a_eff, 1e-18)

    @staticmethod
    def _hist_arrays(hist_map: Dict[int, List[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_u = len(hist_map)
        d_odd = np.empty(n_u, dtype=np.float64)
        k_arr = np.empty(n_u, dtype=np.float64)
        mk_arr = np.empty(n_u, dtype=np.float64)
        for idx, (dv, (sv, kv)) in enumerate(hist_map.items()):
            d_odd[idx] = 2.0 * dv + 1.0
            k_arr[idx] = float(kv)
            mk_arr[idx] = float(sv - kv)
        return d_odd, k_arr, mk_arr

    def _pick_single_quad_shot(
        self,
        nom_d: int,
        lo_min: int,
        nmax: int,
        ps: Dict[str, float],
        *,
        prev_n: int = -1,
        prev_slope_sign: float = 0.0,
        eta: float = 0.0,
    ) -> Tuple[int, float]:
        """Select a single quadrature-steered depth, matching opposite slope to prev_slope_sign."""
        nom_c = min(nmax, max(1, int(nom_d)))
        lo_d = max(min(nom_c, max(1, int(lo_min))), int(round(nom_c * (1.0 - self.win_frac))))
        hi_d = min(nmax, nom_c)
        if hi_d < lo_d:
            lo_d = hi_d = nom_c

        cand_n = np.arange(lo_d, hi_d + 1, dtype=np.int64)
        cand_d = 2.0 * cand_n.astype(np.float64) + 1.0

        th_est = ps["th_cent"]
        w_r1 = math.exp(-min(max(ps["gap1"], 0.0), 20.0) / 3.0)
        w_r2 = 0.5 * math.exp(-min(max(ps["gap2"], 0.0), 20.0) / 3.0)
        if w_r1 > 1e-4:
            e1 = _bhattacharyya_vec(th_est, ps["th_r1"], cand_d, eta=eta)
            e2 = _bhattacharyya_vec(th_est, ps["th_r2"], cand_d, eta=eta)
            e_tot = 0.90 * (w_r1 * e1 + w_r2 * e2)
        else:
            e_tot = np.zeros_like(cand_d)

        if self.depth_bias > 0.0 and hi_d > lo_d:
            e_tot = e_tot + self.depth_bias * (cand_n.astype(np.float64) - float(lo_d)) / float(hi_d - lo_d)

        psi = 2.0 * th_est * cand_d
        if prev_slope_sign > 0.0:
            sc = np.cos(psi + 0.5 * math.pi) + e_tot
        elif prev_slope_sign < 0.0:
            sc = np.cos(psi - 0.5 * math.pi) + e_tot
        else:
            sc = np.abs(np.sin(psi)) + e_tot

        if prev_n > 0:
            min_sep = int(round(self.min_sep_frac * nom_c))
            too_close = np.abs(cand_n - prev_n) < max(2, min_sep)
            if not np.all(too_close):
                sc = np.where(too_close, sc - 0.30, sc)

        idx = int(np.argmax(sc))
        n_pick = int(cand_n[idx])
        slope_sign = math.sin(2.0 * (2.0 * n_pick + 1.0) * th_est)
        return n_pick, slope_sign

    def run_trial(
        self,
        oracle: QuantumAEOracle,
        target_scale_or_budget: int,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        """Execute up to 4 parallel batch rounds and return the estimated amplitude in [0, 1]."""
        _ = rng
        nmax = max(1, int(target_scale_or_budget))
        if oracle.max_depth_cap is not None:
            nmax = min(nmax, max(1, int(oracle.max_depth_cap)))
        eta = float(oracle.eta)

        # Round 1: Compact geometric bootstrap
        d1 = self._get_r1_data(nmax, eta)
        r1_d, r1_s = _fit_budget(list(d1["r1_d"]), list(d1["r1_s"]), oracle.remaining_budget)
        if not r1_d:
            r1_d, r1_s = [0], [1]
        k1 = oracle.measure_batch(r1_d, r1_s)

        hist_map: Dict[int, List[int]] = {}
        for dv, sv, kv in zip(r1_d, r1_s, k1):
            hist_map[int(dv)] = [int(sv), int(kv)]
        cur_max_d = max(hist_map.keys())

        theta = d1["theta1"]
        dw = d1["dw1"]
        if len(r1_d) == len(d1["r1_d"]) and r1_s == d1["r1_s"]:
            ll = d1["const1"] + np.asarray(k1, dtype=np.float64) @ d1["logit1"]
        else:
            d_odd, k_arr, mk_arr = self._hist_arrays(hist_map)
            ll = _eval_exact_logpost(theta, d_odd, k_arr, mk_arr, eta=eta)
        ps = _posterior_summary(theta, dw, ll, cur_max_d)
        sigma_a_target = self.sigma_a_coeff / float(nmax)

        # Round 2: Adaptive mid-high steered bridge + conditional rival killer
        n_r2 = d1["n_r2"]
        cos_th = max(self.cos_floor, math.cos(ps["th_cent"]))
        i_cur = self._effective_i_cur(hist_map, ps, cos_th, eta)
        i_req = (cos_th / sigma_a_target) ** 2
        i_need = i_req - i_cur

        raw_d2: List[int] = []
        raw_s2: List[int] = []
        if i_need > 0.0 and n_r2 > 0:
            i_unit2 = 4.0 * ((2.0 * n_r2 + 1.0) ** 2)
            if i_need <= 1.6 * i_unit2 and ps["gap1"] >= self.tau_r2:
                ns2 = 1
                eff_n2 = min(n_r2, max(min(n_r2, cur_max_d + 1), int(round(0.5 * (math.sqrt(0.55 * i_need / 4.0) - 1.0)))))
            else:
                ns2 = 1 if ps["gap1"] >= self.r2_lean_clean_gap else self.sh_r2
                eff_n2 = n_r2
            _add_steered_rung(
                raw_d2, raw_s2, eff_n2, ns2,
                lo_min=min(eff_n2, cur_max_d + 1), nmax=nmax, ps=ps,
                win_frac=self.win_frac, min_sep_frac=self.min_sep_frac,
                depth_bias=self.depth_bias, eta=eta,
            )
        _add_tiebreaker_shots(
            raw_d2, raw_s2, min(nmax, max(1, cur_max_d)), ps,
            self.tau_r2, self.tau_r2_2, eta=eta, cost_exp=self.tb_cost_exp,
        )
        if raw_d2:
            b_d, b_s = _merge_depths(raw_d2, raw_s2)
            b_d, b_s = _fit_budget(b_d, b_s, oracle.remaining_budget)
            if b_d:
                b_k = oracle.measure_batch(b_d, b_s)
                for dv, sv, kv in zip(b_d, b_s, b_k):
                    di, si, ki = int(dv), int(sv), int(kv)
                    if di in hist_map:
                        hist_map[di][0] += si
                        hist_map[di][1] += ki
                    else:
                        hist_map[di] = [si, ki]
                    if di > cur_max_d:
                        cur_max_d = di
                d_odd, k_arr, mk_arr = self._hist_arrays(hist_map)
                theta, dw, ll = _refine_active_grid(
                    theta, ll, d_odd, k_arr, mk_arr, cur_max_d, eta=eta, pts_per_basin=11.0,
                )
                ps = _posterior_summary(theta, dw, ll, cur_max_d)

        # Round 3: Stage 1 of top payoff (front-loaded 60% of remaining Fisher demand)
        cos_th = max(self.cos_floor, math.cos(ps["th_cent"]))
        i_cur = self._effective_i_cur(hist_map, ps, cos_th, eta)
        i_req = (cos_th / sigma_a_target) ** 2
        i_need = i_req - i_cur

        raw_d3: List[int] = []
        raw_s3: List[int] = []
        r3_pick_n = -1
        r3_slope_sign = 0.0
        s3_taken = 0

        if i_need > 0.0:
            max_i_shot = 4.0 * ((2.0 * nmax + 1.0) ** 2)
            i_r3 = self.r3_front_frac * i_need
            s3 = min(max(1, self.max_top_shots // 2), max(1, int(math.ceil(i_r3 / max_i_shot))))
            n_opt = min(
                nmax,
                max(
                    cur_max_d + 1 if cur_max_d < nmax else nmax,
                    int(round(0.5 * (math.sqrt(i_r3 / (4.0 * float(s3))) - 1.0))),
                ),
            )
            s3_taken = s3
            if s3 == 1:
                r3_pick_n, r3_slope_sign = self._pick_single_quad_shot(
                    n_opt, max(1, int(round(0.84 * n_opt))), nmax, ps, eta=eta,
                )
                raw_d3.append(r3_pick_n)
                raw_s3.append(1)
            else:
                _add_steered_rung(
                    raw_d3, raw_s3, n_opt, s3,
                    lo_min=max(1, int(round(0.84 * n_opt))), nmax=nmax, ps=ps,
                    win_frac=self.win_frac, min_sep_frac=self.min_sep_frac,
                    depth_bias=self.depth_bias, eta=eta,
                )

        _add_tiebreaker_shots(
            raw_d3, raw_s3, min(nmax, max(1, cur_max_d)), ps,
            self.tau_r3, self.tau_r3_2, eta=eta, cost_exp=self.tb_cost_exp,
        )
        if raw_d3:
            b_d, b_s = _merge_depths(raw_d3, raw_s3)
            b_d, b_s = _fit_budget(b_d, b_s, oracle.remaining_budget)
            if b_d:
                b_k = oracle.measure_batch(b_d, b_s)
                for dv, sv, kv in zip(b_d, b_s, b_k):
                    di, si, ki = int(dv), int(sv), int(kv)
                    if di in hist_map:
                        hist_map[di][0] += si
                        hist_map[di][1] += ki
                    else:
                        hist_map[di] = [si, ki]
                    if di > cur_max_d:
                        cur_max_d = di
                d_odd, k_arr, mk_arr = self._hist_arrays(hist_map)
                theta, dw, ll = _refine_active_grid(
                    theta, ll, d_odd, k_arr, mk_arr, cur_max_d, eta=eta, pts_per_basin=12.0,
                )
                ps = _posterior_summary(theta, dw, ll, cur_max_d)

        # Round 4: Re-steered Stage 2 using updated posterior variance + conditional rival killer
        raw_d4: List[int] = []
        raw_s4: List[int] = []
        cos_th = max(self.cos_floor, math.cos(ps["th_cent"]))
        i_cur = self._effective_i_cur(hist_map, ps, cos_th, eta)
        i_req = (cos_th / sigma_a_target) ** 2
        i_need = i_req - i_cur

        if i_need > 0.0:
            max_i_shot = 4.0 * ((2.0 * nmax + 1.0) ** 2)
            s4_cap = min(self.max_r4_shots, max(1, self.max_top_shots - s3_taken))
            s4_need = int(math.ceil(i_need / max_i_shot))
            s4 = min(s4_cap, max(1, s4_need))
            n_opt4 = min(nmax, max(1, int(round(0.5 * (math.sqrt(i_need / (4.0 * float(s4))) - 1.0)))))
            if s4 == 1:
                n_p, _ = self._pick_single_quad_shot(
                    n_opt4, max(1, int(round((1.0 - self.win_frac) * n_opt4))), nmax, ps,
                    prev_n=r3_pick_n, prev_slope_sign=r3_slope_sign, eta=eta,
                )
                raw_d4.append(n_p)
                raw_s4.append(1)
            else:
                _add_steered_rung(
                    raw_d4, raw_s4, n_opt4, s4,
                    lo_min=max(1, int(round((1.0 - self.win_frac) * n_opt4))), nmax=nmax, ps=ps,
                    win_frac=self.win_frac, sym_window=True,
                    min_sep_frac=self.min_sep_frac, depth_bias=self.depth_bias, eta=eta,
                )

        _add_tiebreaker_shots(
            raw_d4, raw_s4, min(nmax, max(1, cur_max_d)), ps,
            self.tau_r4, self.tau_r4_2, eta=eta, cost_exp=self.tb_cost_exp,
        )
        if raw_d4:
            b_d, b_s = _merge_depths(raw_d4, raw_s4)
            b_d, b_s = _fit_budget(b_d, b_s, oracle.remaining_budget)
            if b_d:
                b_k = oracle.measure_batch(b_d, b_s)
                for dv, sv, kv in zip(b_d, b_s, b_k):
                    di, si, ki = int(dv), int(sv), int(kv)
                    if di in hist_map:
                        hist_map[di][0] += si
                        hist_map[di][1] += ki
                    else:
                        hist_map[di] = [si, ki]
                    if di > cur_max_d:
                        cur_max_d = di
                d_odd, k_arr, mk_arr = self._hist_arrays(hist_map)
                theta, dw, ll = _refine_active_grid(
                    theta, ll, d_odd, k_arr, mk_arr, cur_max_d, eta=eta, pts_per_basin=13.0,
                )

        # Final 41-point exact local Bayesian posterior centroid readout around winning basin
        ib = int(np.argmax(ll))
        th_m = float(theta[ib])
        w_b = 0.75 * math.pi / (2.0 * (2.0 * max(1, cur_max_d) + 1.0))
        lo_z = max(1e-7, th_m - w_b)
        hi_z = min(0.5 * math.pi - 1e-7, th_m + w_b)
        th_z = np.linspace(lo_z, hi_z, 41, dtype=np.float64)
        d_odd, k_arr, mk_arr = self._hist_arrays(hist_map)
        ll_z = _eval_exact_logpost(th_z, d_odd, k_arr, mk_arr, eta=eta)
        ll_z -= float(np.max(ll_z))
        wz = np.exp(ll_z)
        wz_sum = float(np.sum(wz))
        if wz_sum <= 1e-300:
            return float(np.clip(math.sin(th_m), 0.0, 1.0))
        return float(np.clip(float(np.dot(wz, np.sin(th_z)) / wz_sum), 0.0, 1.0))
