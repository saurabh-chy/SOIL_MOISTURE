"""Model-based realistic masks: a two-level Markov failure simulator fitted to a network's record.

Level 1 (station outage): all installed depths of a station fail together.
Level 2 (sensor outage): one depth fails while the station is otherwise working.
Each level is a two-state Markov chain. The daily probability of an outage starting depends on
station (and depth) and calendar month; the daily probability of recovery depends on station
(and depth). Estimates are shrunk towards network-wide values so that sparsely observed
stations borrow strength. Only non-target years are used for fitting.

Simulated outages are scaled (start probabilities multiplied by a common factor) so that the
number of hidden recorded cells matches a requested count, which keeps the comparison with the
other mask types at equal missing rate.
"""
from __future__ import annotations

import numpy as np


def _shrink(num, den, prior, a):
    return (num + a * prior) / (den + a)


class FailureModel:
    def __init__(self, shrink: float = 60.0):
        self.a = shrink

    def fit(self, cube, years):
        days = np.concatenate([cube.year_days(y) for y in years])
        days = np.sort(days)
        inst = cube.INST[:, :, days]
        miss = inst & ~cube.OBS[:, :, days]
        any_inst = inst.any(1)
        st_out = any_inst & (miss | ~inst).all(1)                    # station-wide outage
        sen_out = miss & ~st_out[:, None, :]                          # single-sensor outage
        month = cube.dates.month.values[days] - 1
        contiguous = np.r_[False, np.diff(days) == 1]                 # transitions only within runs of days
        n_loc, n_dep, T = miss.shape
        a = self.a

        def rates(state, valid):
            # state (..., T) boolean; valid (..., T) where state is defined
            prev, cur = state[..., :-1], state[..., 1:]
            ok = valid[..., :-1] & valid[..., 1:] & contiguous[None, 1:] if state.ndim == 2 else \
                valid[..., :-1] & valid[..., 1:] & contiguous[None, None, 1:]
            m = month[1:]
            shp = state.shape[:-1]
            starts = np.zeros(shp + (12,))
            risk = np.zeros(shp + (12,))
            for k in range(12):
                sel = ok & (m == k)
                starts[..., k] = (sel & ~prev & cur).sum(-1)
                risk[..., k] = (sel & ~prev).sum(-1)
            ends = (ok & prev & ~cur).sum(-1)
            fdays = (ok & prev).sum(-1)
            g_start = starts.sum(tuple(range(starts.ndim - 1))) / np.maximum(risk.sum(tuple(range(risk.ndim - 1))), 1)
            g_end = ends.sum() / max(fdays.sum(), 1)
            p_start = _shrink(starts, risk, g_start, a)
            p_end = _shrink(ends, fdays, g_end, a / 6)
            return p_start, p_end

        self.st_start, self.st_end = rates(st_out, any_inst)
        self.se_start, self.se_end = rates(sen_out, inst & ~st_out[:, None, :])
        return self

    def simulate(self, cube, days, truth, rng, factor=1.0, burn=90):
        n_loc, n_dep, T = truth.shape
        month = cube.dates.month.values[days] - 1
        mseq = np.r_[month[-burn:], month]                            # burn-in on the year's end months
        st = np.zeros(n_loc, bool)
        se = np.zeros((n_loc, n_dep), bool)
        out = np.zeros((n_loc, n_dep, T), bool)
        for t, mo in enumerate(mseq):
            ps = np.minimum(self.st_start[:, mo] * factor, 0.5)
            st = np.where(st, rng.random(n_loc) > self.st_end, rng.random(n_loc) < ps)
            pe = np.minimum(self.se_start[:, :, mo] * factor, 0.5)
            se = np.where(se, rng.random((n_loc, n_dep)) > self.se_end, rng.random((n_loc, n_dep)) < pe)
            if t >= burn:
                out[:, :, t - burn] = st[:, None] | se
        return out & truth

    def matched(self, cube, days, truth, k, rng, tol=0.02, iters=30):
        """Simulate with the start-rate factor tuned by bisection so that about k recorded cells are hidden."""
        lo, hi = 0.05, 20.0
        best = None
        for _ in range(iters):
            f = np.sqrt(lo * hi)
            state = rng.bit_generator.state
            m = self.simulate(cube, days, truth, rng, f)
            c = m.sum()
            if best is None or abs(c - k) < abs(best[1] - k):
                best = (m, c)
            if abs(c - k) <= tol * k:
                return m
            if c < k:
                lo = f
            else:
                hi = f
        return best[0]
