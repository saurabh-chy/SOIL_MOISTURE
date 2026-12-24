"""Training on realistic gaps, interval coverage and storage-based decisions (RQ4, RQ5).

For every target/donor pair, boosted trees are trained three ways (random point gaps,
random blocks with real outage lengths, replayed real outages), split-conformal intervals
are calibrated by leave-one-year-out under the same mask type, and all models are scored
under random point and replayed test masks. The test donor's own outage pattern is never
used in training or calibration.

Storage sums water content times layer thickness over the chosen depth slots; a station-day
is "dry" when storage is below the station's 25th percentile in the training years.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import masks as MK
from .features import climatology, design_matrix, features, idw_weights


def _train_mask(cube, strategy, y, rng, pattern_years):
    d = cube.year_days(y)
    truth = cube.OBS[:, :, d]
    n = truth.shape[2]
    if strategy == "random":
        return MK.random_rate(truth, 0.25, rng)
    pats = [MK.donor_outages(cube, cube.year_days(p))[:, :, :n] for p in pattern_years if p != y]
    pat = pats[rng.integers(len(pats))]
    if pat.shape[2] < n:
        pat = np.concatenate([pat, np.zeros(pat.shape[:2] + (n - pat.shape[2],), bool)], 2)
    if strategy == "replay":
        return truth & pat
    k = int((truth & pat).sum())
    return MK.random_block(truth, k, MK.run_lengths(pat), rng)


def _design(cube, years, strategy, C, W, rng, pattern_years, reps=2):
    Xs, ys = [], []
    for y in years:
        d = cube.year_days(y)
        truth = cube.OBS[:, :, d]
        for _ in range(reps):
            m = _train_mask(cube, strategy, y, rng, pattern_years)
            av = np.zeros(cube.OBS.shape, bool)
            av[:, :, d] = truth & ~m
            F = features(cube, d, av, C, W)
            X, (l, j, t) = design_matrix(cube, F, m, d)
            Xs.append(X)
            ys.append(cube.V[:, :, d][l, j, t])
    return np.vstack(Xs), np.concatenate(ys)


def _fit(X, y):
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=0).fit(X, y)


def run_enhancements(cube, targets, pool, storage_slots, layer_mm=300.0, clim_years=None, log=print,
                     dry_quantiles=(10, 25, 50)):
    clim_years = clim_years or sorted(set(cube.year.tolist()))
    W = idw_weights(cube.XY)
    S_idx = list(storage_slots)
    lw = np.broadcast_to(np.asarray(layer_mm, float), (len(S_idx),))[None, :, None]   # mm per slot
    rows = []
    t0 = time.time()
    for tg in targets:
        P = [y for y in pool if y != tg]
        C = climatology(cube, np.concatenate([cube.year_days(y) for y in clim_years if y != tg]))
        dtr = np.concatenate([cube.year_days(y) for y in P])
        Str = (lw * cube.V[:, S_idx][:, :, dtr]).sum(1)
        ok = cube.OBS[:, S_idx][:, :, dtr].all(1)
        thrq = {q: np.array([np.percentile(Str[i][ok[i]], q) if ok[i].sum() > 50 else np.nan for i in range(Str.shape[0])])
                for q in dry_quantiles}
        thr = thrq[25]
        for dn in P:
            pat_years = [y for y in P if y != dn]
            rng = np.random.default_rng(100 * tg + dn)
            models, q = {}, {}
            for s in ["random", "block", "replay"]:
                X, y = _design(cube, P, s, C, W, rng, pat_years)
                models[s] = _fit(X, y)
                res = []
                for cy in P:
                    Xa, ya = _design(cube, [p for p in P if p != cy], s, C, W, rng, pat_years, reps=1)
                    Xc, yc = _design(cube, [cy], s, C, W, rng, pat_years, reps=1)
                    res.append(np.abs(_fit(Xa, ya).predict(Xc) - yc))
                res = np.concatenate(res)
                q[s] = {80: np.quantile(res, 0.80), 95: np.quantile(res, 0.95)}
            td, dd = cube.year_days(tg), cube.year_days(dn)
            n = min(len(td), len(dd))
            td, dd = td[:n], dd[:n]
            truth = cube.OBS[:, :, td]
            rep = MK.replay(truth, MK.donor_outages(cube, dd))
            rp = MK.random_point(truth, int(rep.sum()), rng)
            for tm, m in [("random point", rp), ("replayed real outages", rep)]:
                av = np.zeros(cube.OBS.shape, bool)
                av[:, :, td] = truth & ~m
                F = features(cube, td, av, C, W)
                X, (l, j, t) = design_matrix(cube, F, m, td)
                yt = cube.V[:, :, td][l, j, t]
                preds = {f"boosted, trained on {s}": models[s].predict(X) for s in models}
                preds["IDW anomaly"] = F["idwa"][l, j, t]
                preds["climatology"] = F["clim"][l, j, t]
                full_ok = truth[:, S_idx].all(1)
                msk_any = m[:, S_idx].any(1) & full_ok
                S_true = (lw * np.where(full_ok[:, None, :], cube.V[:, S_idx][:, :, td], 0)).sum(1)
                ls, ts = np.nonzero(msk_any)
                okthr = ~np.isnan(thr[ls])
                for name, p in preds.items():
                    e = p - yt
                    Vh = np.where(m, np.nan, cube.V[:, :, td])
                    Vh[l, j, t] = p
                    S_hat = (lw * np.nan_to_num(Vh[:, S_idx])).sum(1)
                    dry_t = S_true[ls, ts] < thr[ls]
                    dry_h = S_hat[ls, ts] < thr[ls]
                    ds = (S_hat - S_true)[ls, ts][okthr]
                    r = dict(target=tg, donor=dn, test_mask=tm, method=name, n=len(e), sse=float((e ** 2).sum()),
                             st_n=int(okthr.sum()), st_sse=float((ds ** 2).sum()), st_bias=float(ds.mean()) if len(ds) else np.nan,
                             wrong=int((dry_t != dry_h)[okthr].sum()), dry_days=int(dry_t[okthr].sum()),
                             missed_dry=int((dry_t & ~dry_h)[okthr].sum()))
                    for qq, tq in thrq.items():
                        okq = ~np.isnan(tq[ls])
                        dt, dh = S_true[ls, ts] < tq[ls], S_hat[ls, ts] < tq[ls]
                        r[f"wrong_q{qq}"] = int((dt != dh)[okq].sum())
                        r[f"missed_q{qq}"] = int((dt & ~dh)[okq].sum())
                        r[f"dry_q{qq}"] = int(dt[okq].sum())
                        r[f"n_q{qq}"] = int(okq.sum())
                    if name.startswith("boosted"):
                        s = name.split("on ")[1]
                        r.update(cov80=float((np.abs(e) <= q[s][80]).mean()), cov95=float((np.abs(e) <= q[s][95]).mean()),
                                 q95=float(q[s][95]))
                    rows.append(r)
            log(f"{tg}/{dn} done {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


def summarise(R: pd.DataFrame) -> dict:
    pp = R.assign(rmse=np.sqrt(R.sse / R.n), st_rmse=np.sqrt(R.st_sse / R.st_n), wrong_pct=100 * R.wrong / R.st_n,
                  missed_pct=100 * R.missed_dry / R.dry_days.replace(0, np.nan))
    out = {}
    for v in ["rmse", "st_rmse", "wrong_pct", "missed_pct", "cov80", "cov95", "q95"]:
        if v in pp:
            out[v] = pp.pivot_table(index="method", columns="test_mask", values=v)
    rp = pp[pp.test_mask == "replayed real outages"].pivot_table(index=["target", "donor"], columns="method", values="rmse")
    rel = rp["boosted, trained on replay"] / rp["boosted, trained on random"] - 1
    b = [rel.sample(len(rel), replace=True, random_state=i).mean() for i in range(2000)]
    out["train_replay_vs_random"] = (rel.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), (rel < 0).mean())
    c = pp[pp.method == "boosted, trained on random"]
    c = c[c.test_mask == "replayed real outages"].cov95
    out["cov95_random_trained_range"] = (c.min(), c.max())
    return out
