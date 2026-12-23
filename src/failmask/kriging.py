"""Residual ordinary kriging.

Each station's day-of-year climatology is removed, the anomalies are kriged in space
day by day with an exponential variogram fitted per depth on training days, and the
target's climatology is added back. Kriging weights are cached by availability pattern,
because many days share the same set of working stations.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def exp_variogram(h, nugget, psill, rng):
    return nugget + psill * (1.0 - np.exp(-h / np.maximum(rng, 1e-6)))


def fit_variograms(cube, train_days: np.ndarray, C: np.ndarray, n_bins: int = 12, max_days: int = 600,
                   seed: int = 0) -> list:
    """One exponential variogram per depth, fitted to the empirical semivariogram of anomalies."""
    rng = np.random.default_rng(seed)
    days = train_days if len(train_days) <= max_days else rng.choice(train_days, max_days, replace=False)
    XY = cube.XY
    D = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(len(XY), 1)
    d_pairs = D[iu]
    edges = np.quantile(d_pairs, np.linspace(0, 1, n_bins + 1))
    params = []
    doy = cube.doy
    for j in range(cube.V.shape[1]):
        sums = np.zeros(n_bins)
        cnt = np.zeros(n_bins)
        for t in days:
            o = cube.OBS[:, j, t]
            a = cube.V[:, j, t] - C[:, j, doy[t] - 1]
            ok = o[iu[0]] & o[iu[1]]
            if ok.sum() < 10:
                continue
            g = 0.5 * (a[iu[0]][ok] - a[iu[1]][ok]) ** 2
            b = np.clip(np.searchsorted(edges, d_pairs[ok], side="right") - 1, 0, n_bins - 1)
            np.add.at(sums, b, g)
            np.add.at(cnt, b, 1)
        h = 0.5 * (edges[:-1] + edges[1:])
        gam = sums / np.maximum(cnt, 1)
        p0 = [gam[0] * 0.5, max(gam[-1] - gam[0] * 0.5, 1e-6), np.median(d_pairs)]
        try:
            p, _ = curve_fit(exp_variogram, h, gam, p0=p0,
                             bounds=([0, 1e-9, 1.0], [np.inf, np.inf, 10 * d_pairs.max()]), maxfev=20000)
        except RuntimeError:
            p = np.array(p0)
        params.append(tuple(p))
    return params


class ResidualKriging:
    def __init__(self, cube, C: np.ndarray, params: list):
        self.cube, self.C, self.params = cube, C, params
        XY = cube.XY
        self.D = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))
        self._cache = {}

    def _weights(self, j: int, avail_vec: np.ndarray):
        key = (j, avail_vec.tobytes())
        if key in self._cache:
            return self._cache[key]
        S = np.flatnonzero(avail_vec)
        nug, ps, rg = self.params[j]
        m = len(S)
        G = np.ones((m + 1, m + 1))
        G[:m, :m] = exp_variogram(self.D[np.ix_(S, S)], nug, ps, rg)
        np.fill_diagonal(G[:m, :m], 0.0)
        G[m, m] = 0.0
        R = np.ones((m + 1, self.D.shape[0]))
        R[:m] = exp_variogram(self.D[S], nug, ps, rg)
        sol = np.linalg.lstsq(G, R, rcond=None)[0]          # (m+1) x n_loc
        w = sol[:m]                                         # weights for each target station
        var = (w * R[:m]).sum(0) + sol[m]                   # kriging variance per target
        self._cache[key] = (S, w, np.maximum(var, 0.0))
        return self._cache[key]

    def predict(self, days: np.ndarray, avail: np.ndarray):
        """Prediction and kriging variance for every station x depth x day in `days`."""
        cube, C = self.cube, self.C
        n_loc, n_dep = cube.V.shape[:2]
        pred = np.full((n_loc, n_dep, len(days)), np.nan)
        var = np.full_like(pred, np.nan)
        doy = cube.doy
        for ti, t in enumerate(days):
            clim = C[:, :, doy[t] - 1]
            for j in range(n_dep):
                a = avail[:, j, t]
                if a.sum() < 3:
                    pred[:, j, ti] = clim[:, j]
                    var[:, j, ti] = sum(self.params[j][:2])
                    continue
                S, w, v = self._weights(j, a)
                anom = cube.V[S, j, t] - clim[S, j]
                pred[:, j, ti] = clim[:, j] + w.T @ anom
                var[:, j, ti] = v
        return pred, var
