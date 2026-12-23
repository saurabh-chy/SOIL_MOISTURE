"""Pilot 2: (1) failure-aware training, (2) root-zone storage decisions, (3) interval coverage."""
import numpy as np, pandas as pd, time, sys
from sklearn.ensemble import HistGradientBoostingRegressor
import masks as M   # reuses cube, features, climatology, masks helpers
V, OBS, INST = M.V, M.OBS, M.INST
YEARS = [2011, 2012, 2013, 2014, 2015]
LAYER_MM = 300.0      # each of the 5 sensors represents a 30 cm layer of the 0-150 cm profile

def yd(y): return M.year_days(y)

def donor_missing(y):
    d = yd(y); return INST[:,:,d] & ~OBS[:,:,d]

def make_mask(strategy, y, rng, pattern_years):
    """mask for training/calibration year y under a strategy; pattern_years = years whose outages may be used"""
    d = yd(y); truth = OBS[:,:,d]; n = truth.shape[2]
    if strategy == "random":
        return truth & (rng.random(truth.shape) < 0.25)
    pats = [donor_missing(p)[:,:,:n] for p in pattern_years if p != y]
    pat = pats[rng.integers(len(pats))]
    if pat.shape[2] < n: pat = np.concatenate([pat, np.zeros(pat.shape[:2]+(n-pat.shape[2],), bool)], 2)
    if strategy == "replay":
        return truth & pat
    if strategy == "block":   # real outage lengths, random sensors and start days, same count as a replay mask
        k = (truth & pat).sum(); rl = M.run_lengths(pat); m = np.zeros(truth.shape, bool)
        while (m & truth).sum() < k:
            L = int(rng.choice(rl)); l = rng.integers(truth.shape[0]); j = rng.integers(5); t0 = rng.integers(0, max(1, n-L))
            m[l,j,t0:t0+L] = True
        return m & truth

def design(years, strategy, C, rng, pattern_years, reps=2):
    Xs, ys = [], []
    for y in years:
        d = yd(y); truth = OBS[:,:,d]
        for _ in range(reps):
            m = make_mask(strategy, y, rng, pattern_years)
            av = np.zeros(OBS.shape, bool); av[:,:,d] = truth & ~m
            F = M.features(d, av, C); X,(l,j,t) = M.featmat(F, m, d)
            Xs.append(X); ys.append(V[:,:,d][l,j,t])
    return np.vstack(Xs), np.concatenate(ys)

def fit(X, y):
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=0).fit(X, y)

def storage_thresholds(train_years):
    """each station's 25th percentile of 0-150 cm storage (mm) over training days with all 5 depths observed"""
    d = np.concatenate([yd(y) for y in train_years]); S = LAYER_MM*V[:,:,d].sum(1); ok = OBS[:,:,d].all(1)
    return np.array([np.percentile(S[l][ok[l]], 25) if ok[l].sum() > 50 else np.nan for l in range(S.shape[0])])

rows = []; t0 = time.time()
for tg in [2012, 2013, 2014, 2015]:
    P = [y for y in YEARS if y != tg]
    C = M.climatology(np.concatenate([yd(y) for y in range(2007, 2017) if y != tg]))
    thr = storage_thresholds(P)
    for dn in P:
        pat_years = [y for y in P if y != dn]          # never train on the test donor's outage pattern
        rng = np.random.default_rng(100*tg + dn)
        models, q = {}, {}
        for s in ["random", "block", "replay"]:
            X, y = design(P, s, C, rng, pat_years); models[s] = fit(X, y)
            # leave-one-year-out residuals for conformal calibration
            res = []
            for cy in P:
                Xa, ya = design([p for p in P if p != cy], s, C, rng, pat_years, reps=1)
                Xc, yc = design([cy], s, C, rng, pat_years, reps=1)
                res.append(np.abs(fit(Xa, ya).predict(Xc) - yc))
            res = np.concatenate(res); q[s] = {80: np.quantile(res, 0.80), 95: np.quantile(res, 0.95)}
        # test masks: replayed donor outages, and a random point mask of the same size
        td = yd(tg); dd = yd(dn); n = min(len(td), len(dd)); td, dd = td[:n], dd[:n]
        truth = OBS[:,:,td]; rep = truth & donor_missing(dn)[:,:,:n]
        k = rep.sum(); pick = rng.choice(np.flatnonzero(truth), k, replace=False)
        rp = np.zeros(truth.size, bool); rp[pick] = True; rp = rp.reshape(truth.shape)
        for tm, m in [("random point", rp), ("replayed real outages", rep)]:
            av = np.zeros(OBS.shape, bool); av[:,:,td] = truth & ~m
            F = M.features(td, av, C); X,(l,j,t) = M.featmat(F, m, td); yt = V[:,:,td][l,j,t]
            preds = {f"boosted, trained on {s}": models[s].predict(X) for s in models}
            preds["IDW anomaly"] = F["idwa"][l,j,t]; preds["climatology"] = F["clim"][l,j,t]
            full_ok = truth.all(1)                      # station-days with all 5 depths recorded
            msk_any = m.any(1) & full_ok
            S_true = LAYER_MM*np.where(full_ok[:,None,:], V[:,:,td], 0).sum(1)
            for name, p in preds.items():
                e = p - yt
                Vh = np.where(m, np.nan, V[:,:,td]); Vh[l,j,t] = p
                S_hat = LAYER_MM*np.nan_to_num(Vh).sum(1)
                ls, ts = np.nonzero(msk_any)
                dry_t = S_true[ls,ts] < thr[ls]; dry_h = S_hat[ls,ts] < thr[ls]; okthr = ~np.isnan(thr[ls])
                r = dict(target=tg, donor=dn, test_mask=tm, method=name, n=len(e), sse=float((e**2).sum()), bias=float(e.mean()),
                         st_n=int(okthr.sum()), st_sse=float(((S_hat-S_true)[ls,ts][okthr]**2).sum()), st_bias=float((S_hat-S_true)[ls,ts][okthr].mean()),
                         wrong=int((dry_t != dry_h)[okthr].sum()), dry_days=int(dry_t[okthr].sum()), missed_dry=int((dry_t & ~dry_h)[okthr].sum()))
                if name.startswith("boosted"):
                    s = name.split("on ")[1]
                    r["cov80"] = float((np.abs(e) <= q[s][80]).mean()); r["cov95"] = float((np.abs(e) <= q[s][95]).mean()); r["q95"] = q[s][95]
                rows.append(r)
        print(f"{tg}/{dn} done {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_pickle("pilot2.pkl")
