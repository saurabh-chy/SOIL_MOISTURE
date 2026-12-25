"""Random vs realistic masks: run every method under every mask for one target year."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import masks as MK
from .features import climatology, design_matrix, features, idw_weights
from .kriging import ResidualKriging, fit_variograms

ALL_METHODS = ["climatology", "persistence", "IDW", "IDW anomaly", "kriging", "boosted trees", "LSTM", "GRIN-style"]
POOL = [2011, 2012, 2013, 2014, 2015]


def train_boosted(cube, train_years, C, W, rate=0.345, seed=7):
    """Boosted trees developed the usual way: features computed under random point masking."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for y in train_years:
        d = cube.year_days(y)
        truth = cube.OBS[:, :, d]
        m = MK.random_rate(truth, rate, rng)
        avail = np.zeros(cube.OBS.shape, bool)
        avail[:, :, d] = truth & ~m
        F = features(cube, d, avail, C, W)
        X, (l, j, t) = design_matrix(cube, F, m, d)
        Xs.append(X)
        ys.append(cube.V[:, :, d][l, j, t])
    mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    return mdl.fit(np.vstack(Xs), np.concatenate(ys))


def make_masks(cube, target, donor, seeds=(0, 1, 2)):
    td, dd = cube.year_days(target), cube.year_days(donor)
    n = min(len(td), len(dd))
    td, dd = td[:n], dd[:n]
    truth = cube.OBS[:, :, td]
    donor_miss = MK.donor_outages(cube, dd)
    out = {"replay": MK.replay(truth, donor_miss)}
    k = int(out["replay"].sum())
    lengths = MK.run_lengths(donor_miss)
    for s in seeds:
        rng = np.random.default_rng(1000 * target + 10 * donor + s)
        out[f"random_point_{s}"] = MK.random_point(truth, k, rng)
        out[f"random_block_{s}"] = MK.random_block(truth, k, lengths, rng)
    return td, truth, out, k


def run_target(cube, target, methods=ALL_METHODS, pool=POOL, clim_years=None, lstm_kwargs=None, grin_kwargs=None,
               log=print, by_station=False, extra_masks=None, group_fn=None, seeds=(0, 1, 2)):
    t0 = time.time()
    train_years = [y for y in pool if y != target]
    clim_years = clim_years or sorted(set(cube.year.tolist()))
    train_days = np.concatenate([cube.year_days(y) for y in clim_years if y != target])
    C = climatology(cube, train_days)
    W = idw_weights(cube.XY)
    boosted = train_boosted(cube, train_years, C, W) if "boosted trees" in methods else None
    krig = ResidualKriging(cube, C, fit_variograms(cube, train_days, C)) if "kriging" in methods else None
    lstm = None
    if "LSTM" in methods:
        from .lstm import LSTMGapFill, select_neighbours
        nb = select_neighbours(cube, train_days, C)
        lstm = LSTMGapFill(cube, C, nb).fit(train_years, lambda truth, y, rng: MK.random_rate(truth, 0.25, rng),
                                            **(lstm_kwargs or {}))
    grin = None
    if "GRIN-style" in methods:
        from .grin import GRINImputer
        grin = GRINImputer(cube, C).fit(train_years, **({"epochs": 20} | (grin_kwargs or {})))
    log(f"[{target}] models ready in {time.time() - t0:.0f}s")
    rows = []
    for donor in [y for y in pool if y != target]:
        td, truth, M, k = make_masks(cube, target, donor, seeds=seeds)
        if extra_masks is not None:
            M.update(extra_masks(cube, target, donor, td, truth, k))
        for name, m in M.items():
            avail = np.zeros(cube.OBS.shape, bool)
            avail[:, :, td] = truth & ~m
            F = features(cube, td, avail, C, W)
            l, j, ti = np.nonzero(m)
            y = cube.V[:, :, td][l, j, ti]
            preds, extra = {}, {}
            if "climatology" in methods: preds["climatology"] = F["clim"][l, j, ti]
            if "persistence" in methods: preds["persistence"] = F["per"][l, j, ti]
            if "IDW" in methods: preds["IDW"] = F["idw"][l, j, ti]
            if "IDW anomaly" in methods: preds["IDW anomaly"] = F["idwa"][l, j, ti]
            if boosted is not None:
                X, _ = design_matrix(cube, F, m, td)
                preds["boosted trees"] = boosted.predict(X)
            if krig is not None:
                kp, kv = krig.predict(td, avail)
                preds["kriging"] = kp[l, j, ti]
                extra["kriging"] = np.sqrt(kv[l, j, ti])
            if lstm is not None:
                preds["LSTM"] = lstm.predict_cells(avail, l, j, td[ti])
            if grin is not None:
                preds["GRIN-style"] = grin.predict_year(td, avail)[l, j, ti]
            mask_type = "replay" if name == "replay" else name.rsplit("_", 1)[0]
            for meth, p in preds.items():
                e = p - y
                if group_fn is not None:
                    g = group_fn(td[ti], j)
                    for gv in np.unique(g):
                        sel = g == gv
                        rows.append(dict(target=target, donor=donor, mask=mask_type, mask_id=name, method=meth,
                                         group=gv, n=int(sel.sum()), sse=float((e[sel] ** 2).sum())))
                    continue
                if by_station:
                    n_loc = cube.V.shape[0]
                    key = j * n_loc + l
                    K = len(cube.depths) * n_loc
                    nn = np.bincount(key, minlength=K)
                    ss = np.bincount(key, e ** 2, minlength=K)
                    for kk in np.flatnonzero(nn):
                        rows.append(dict(target=target, donor=donor, mask=mask_type, mask_id=name, method=meth,
                                         depth=cube.depth_labels[kk // n_loc], station=cube.locs[kk % n_loc],
                                         n=int(nn[kk]), sse=float(ss[kk])))
                    continue
                for dep in range(len(cube.depths)):
                    sel = j == dep
                    r = dict(target=target, donor=donor, mask=mask_type, mask_id=name, method=meth,
                             depth=cube.depth_labels[dep], n=int(sel.sum()), sse=float((e[sel] ** 2).sum()),
                             sae=float(np.abs(e[sel]).sum()), se=float(e[sel].sum()), missrate=k / truth.sum())
                    if meth in extra:
                        r["cov95"] = float((np.abs(e[sel]) <= 1.96 * extra[meth][sel]).sum())
                    rows.append(r)
        log(f"[{target}] donor {donor} done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)
