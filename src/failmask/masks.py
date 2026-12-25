"""Failure-mask generators.

All masks are boolean arrays shaped like the target-year slice of the cube
(n_loc, n_depth, n_day). True = hide this recorded value and score its reconstruction.
Masks are only ever placed on recorded values (truth), so every masked cell has a known answer.

Mask types
----------
random_point : cells drawn uniformly from recorded values (current practice; MCAR)
random_block : outages with lengths drawn from a real outage-length distribution,
               placed at random stations, depths and start days
replay       : the real outage pattern of a donor year, aligned by day of year
"""
from __future__ import annotations

import numpy as np


def run_lengths(miss: np.ndarray) -> np.ndarray:
    """Lengths of consecutive True runs along the last axis, for every station x depth."""
    out = []
    m = miss.reshape(-1, miss.shape[-1])
    for row in m:
        c = 0
        for v in row:
            if v:
                c += 1
            elif c:
                out.append(c)
                c = 0
        if c:
            out.append(c)
    return np.array(out, dtype=int)


def donor_outages(cube, donor_days: np.ndarray) -> np.ndarray:
    """Real outages of a donor period: installed but not recorded."""
    return cube.INST[:, :, donor_days] & ~cube.OBS[:, :, donor_days]


def replay(truth: np.ndarray, donor_miss: np.ndarray) -> np.ndarray:
    n = truth.shape[-1]
    dm = donor_miss[:, :, :n]
    if dm.shape[-1] < n:
        dm = np.concatenate([dm, np.zeros(dm.shape[:2] + (n - dm.shape[-1],), bool)], -1)
    return truth & dm


def random_point(truth: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    cand = np.flatnonzero(truth)
    pick = rng.choice(cand, size=min(k, cand.size), replace=False)
    m = np.zeros(truth.size, bool)
    m[pick] = True
    return m.reshape(truth.shape)


def random_block(truth: np.ndarray, k: int, lengths: np.ndarray, rng: np.random.Generator,
                 max_tries: int = 100000) -> np.ndarray:
    """Place outages of real lengths at random positions until >= k recorded cells are hidden."""
    n_loc, n_dep, n = truth.shape
    m = np.zeros(truth.shape, bool)
    tries = 0
    hidden = 0                                   # running count of hidden recorded cells (same result, faster)
    while hidden < k and tries < max_tries:
        L = int(rng.choice(lengths))
        l, j = rng.integers(n_loc), rng.integers(n_dep)
        t0 = rng.integers(0, max(1, n - L))
        seg = m[l, j, t0:t0 + L]
        hidden += int((truth[l, j, t0:t0 + L] & ~seg).sum())
        m[l, j, t0:t0 + L] = True
        tries += 1
    return m & truth


def random_rate(truth: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Random point mask by rate (used to build training data the 'usual' way)."""
    return truth & (rng.random(truth.shape) < rate)
