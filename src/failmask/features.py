"""Shared predictors: station climatology, IDW, anomaly IDW, persistence and gap length."""
from __future__ import annotations

import numpy as np

from .caf import DEPTHS


def idw_weights(XY: np.ndarray, power: float = 2.0) -> np.ndarray:
    D = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))
    return np.where(D > 0, 1.0 / np.maximum(D, 1.0) ** power, 0.0)


def climatology(cube, train_days: np.ndarray, window: int = 31, min_n: int = 20) -> np.ndarray:
    """Station x depth x 365 day-of-year mean from training days, circularly smoothed.
    Falls back to the network mean where a station has too few training readings."""
    n_loc, n_dep = cube.V.shape[:2]
    S = np.zeros((n_loc, n_dep, 365))
    N = np.zeros((n_loc, n_dep, 365))
    doy = cube.doy
    for t in train_days:
        o = cube.OBS[:, :, t]
        S[:, :, doy[t] - 1] += np.where(o, cube.V[:, :, t], 0)
        N[:, :, doy[t] - 1] += o
    h = window // 2
    k = np.ones(window)

    def smooth(a):
        ap = np.concatenate([a[..., -h:], a, a[..., :h]], -1)
        return np.apply_along_axis(lambda r: np.convolve(r, k, "valid"), -1, ap)

    Ss, Ns = smooth(S), smooth(N)
    C = np.where(Ns > min_n, Ss / np.maximum(Ns, 1), np.nan)
    net = np.nansum(Ss, 0) / np.maximum(Ns.sum(0), 1)
    return np.where(np.isnan(C), net[None], C)


def features(cube, days: np.ndarray, avail: np.ndarray, C: np.ndarray, W: np.ndarray) -> dict:
    """Predictors for every station x depth x day in `days`, using only cells where avail is True.

    Returns arrays shaped (n_loc, n_depth, len(days)):
      clim  station climatology
      idw   IDW of raw values (falls back to clim)
      idwa  climatology + IDW of neighbours' anomalies
      per   last available value of the same sensor (falls back to clim)
      gap   days since that value (capped at 999)
      nav   weighted count of available neighbours
      noneigh  True where no neighbour was available
    """
    T = len(days)
    A = avail[:, :, days]
    Vd = np.where(A, cube.V[:, :, days], 0.0)
    doy = cube.doy
    clim = C[:, :, doy[days] - 1]
    Af = A.astype(float)
    Wb = (W > 0).astype(float)
    idw = np.full(A.shape, np.nan)
    ian = np.full(A.shape, np.nan)
    nav = np.zeros(A.shape)
    Van = np.where(A, cube.V[:, :, days] - clim, 0.0)
    for j in range(A.shape[1]):
        den = W @ Af[:, j, :]
        idw[:, j, :] = np.where(den > 0, (W @ Vd[:, j, :]) / np.maximum(den, 1e-12), np.nan)
        ian[:, j, :] = np.where(den > 0, (W @ Van[:, j, :]) / np.maximum(den, 1e-12), np.nan)
        nav[:, j, :] = Wb @ Af[:, j, :]
    per = np.full(A.shape, np.nan)
    gap = np.full(A.shape, 999.0)
    last = np.full(A.shape[:2], np.nan)
    lastt = np.full(A.shape[:2], -10 ** 6)
    for t in range(T):
        per[:, :, t] = last
        gap[:, :, t] = np.minimum(t - lastt, 999)
        a = A[:, :, t]
        last = np.where(a, cube.V[:, :, days[t]], last)
        lastt = np.where(a, t, lastt)
    return dict(
        clim=clim,
        idw=np.where(np.isnan(idw), clim, idw),
        idwa=clim + np.where(np.isnan(ian), 0.0, ian),
        per=np.where(np.isnan(per), clim, per),
        gap=gap, nav=nav, noneigh=np.isnan(ian),
    )


def design_matrix(cube, F: dict, sel: np.ndarray, days: np.ndarray):
    """Tabular features for the boosted-tree model at cells where sel is True."""
    l, j, t = np.nonzero(sel)
    dd = cube.doy[np.asarray(days)[t]]
    XY = cube.XY
    X = np.column_stack([
        F["idw"][l, j, t], F["clim"][l, j, t], F["per"][l, j, t], np.log1p(F["gap"][l, j, t]),
        F["nav"][l, j, t], F["idwa"][l, j, t], np.array(DEPTHS)[j],
        np.sin(2 * np.pi * dd / 365), np.cos(2 * np.pi * dd / 365),
        XY[l, 0] - XY[:, 0].mean(), XY[l, 1] - XY[:, 1].mean(),
    ])
    return X, (l, j, t)
