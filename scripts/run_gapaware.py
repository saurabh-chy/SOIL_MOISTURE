"""Gap-aware prediction intervals and (Cook Farm) plant-available-water decisions.

Gap-aware intervals: split-conformal residuals of boosted trees (trained on random point gaps, as in
current practice) are calibrated leave-one-year-out and grouped by gap class (days since the sensor's last
reading: 1-3, 4-14, 15-60, >60) x neighbour availability (at least half of the usual neighbours recorded or
not). Four interval variants are compared under random point and replayed test masks:
  global/random  one quantile, calibration residuals from random point gaps (current practice)
  global/block   one quantile, calibration residuals from random blocks with real outage lengths
  gap/random     quantile per class, random point calibration (classes with <50 residuals fall back to global)
  gap/block      quantile per class, random block calibration
The test donor's outage pattern is never used in calibration.

Plant-available water (Cook Farm only): field capacity and wilting point from Saxton and Rawls (2006) using
each station-depth's measured sand and clay (organic matter 2%). Root-zone depletion over 0-165 cm is
sum((FC - theta)+ x layer thickness); an irrigation trigger is depletion > 50% of total available water
(FAO-56 management allowed depletion for wheat). Reconstructed and recorded storage are compared on
station-days with all depths recorded and at least one masked.

    python scripts/run_gapaware.py --network caf
    python scripts/run_gapaware.py --network oznet
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask import masks as MK  # noqa: E402
from failmask.enhance import _design, _fit  # noqa: E402
from failmask.features import climatology, design_matrix, features, idw_weights  # noqa: E402

NET = {"caf": dict(raw="data/raw/caf", targets=[2012, 2013, 2014, 2015], pool=[2011, 2012, 2013, 2014, 2015],
                   slots=[0, 1, 2, 3, 4], layer_mm=[450, 300, 300, 300, 300]),
       "oznet": dict(raw="data/raw/oznet", targets=[2007, 2008, 2009, 2010], pool=[2006, 2007, 2008, 2009, 2010],
                     slots=[1, 2, 3], layer_mm=[300, 300, 300])}
GAP_EDGES = [0, 3, 14, 60, 10 ** 6]
LEVELS = (80, 95)

ap = argparse.ArgumentParser()
ap.add_argument("--network", choices=list(NET), default="caf")
ap.add_argument("--raw", default=None)
ap.add_argument("--paw_only", action="store_true", help="skip intervals; irrigation-trigger sensitivity only")
ap.add_argument("--mads", type=float, nargs="*", default=[0.5], help="depletion fractions for the trigger")
a = ap.parse_args()
cfg = NET[a.network]
if a.network == "caf":
    from failmask.caf import load_caf
    cube = load_caf(a.raw or cfg["raw"])
else:
    from failmask.ismn_net import load_ismn_network
    cube = load_ismn_network(a.raw or cfg["raw"])
out = Path("results" if a.network == "caf" else "results/oznet")
W = idw_weights(cube.XY)
nav_full = (W > 0).sum(1)                       # usual number of neighbours per station


def classes(F, l, j, t):
    g = np.digitize(F["gap"][l, j, t], GAP_EDGES[1:-1], right=True)          # 0..3
    nb = F["nav"][l, j, t] >= 0.5 * nav_full[l]
    return g * 2 + nb.astype(int)


def calib(P, strategy, C, rng, pat_years):
    """Leave-one-year-out residuals and their classes under the given training mask strategy."""
    res, cls = [], []
    for cy in P:
        Xa, ya = _design(cube, [p for p in P if p != cy], "random", C, W, rng, pat_years, reps=1)
        mdl = _fit(Xa, ya)
        d = cube.year_days(cy)
        truth = cube.OBS[:, :, d]
        from failmask.enhance import _train_mask
        m = _train_mask(cube, strategy, cy, rng, pat_years)
        av = np.zeros(cube.OBS.shape, bool)
        av[:, :, d] = truth & ~m
        F = features(cube, d, av, C, W)
        X, (l, j, t) = design_matrix(cube, F, m, d)
        res.append(np.abs(mdl.predict(X) - cube.V[:, :, d][l, j, t]))
        cls.append(classes(F, l, j, t))
    return np.concatenate(res), np.concatenate(cls)


def quantiles(res, cls, lev):
    g = np.quantile(res, lev / 100)
    q = np.full(8, g)
    for c in range(8):
        r = res[cls == c]
        if len(r) >= 50:
            q[c] = np.quantile(r, lev / 100)
    return g, q


# plant-available water (Cook Farm)
paw = None
if a.network == "caf":
    ps = pd.read_csv(Path(a.raw or cfg["raw"]) / "CAF_ParticleSize.txt", sep="\t")
    bd = pd.read_csv(Path(a.raw or cfg["raw"]) / "CAF_BulkDensity.txt", sep="\t")
    d = ps.merge(bd, on=["Location", "Depth"])
    S, Cl, OM = d.Sand / 100, d.Clay / 100, 2.0
    t15 = -0.024 * S + 0.487 * Cl + 0.006 * OM + 0.005 * S * OM - 0.013 * Cl * OM + 0.068 * S * Cl + 0.031
    t33 = -0.251 * S + 0.195 * Cl + 0.011 * OM + 0.006 * S * OM - 0.027 * Cl * OM + 0.452 * S * Cl + 0.299
    d["wp"] = t15 + (0.14 * t15 - 0.02)
    d["fc"] = t33 + (1.283 * t33 ** 2 - 0.374 * t33 - 0.015)
    FC = np.full((len(cube.locs), 5), np.nan)
    WP = np.full((len(cube.locs), 5), np.nan)
    li = {s: i for i, s in enumerate(cube.locs)}
    dj = {30: 0, 60: 1, 90: 2, 120: 3, 150: 4}
    for r in d.itertuples():
        if r.Location in li and r.Depth in dj:
            FC[li[r.Location], dj[r.Depth]] = r.fc
            WP[li[r.Location], dj[r.Depth]] = r.wp
    for j in range(5):                                           # fill missing with depth means
        FC[np.isnan(FC[:, j]), j] = np.nanmean(FC[:, j])
        WP[np.isnan(WP[:, j]), j] = np.nanmean(WP[:, j])
    lw = np.array(cfg["layer_mm"], float)
    TAW = ((FC - WP) * lw).sum(1)                                # mm per station
    paw = (FC, WP, lw, TAW)

rows, prow = [], []
cal_random = {}
t0 = time.time()
for tg in cfg["targets"]:
    P = [y for y in cfg["pool"] if y != tg]
    C = climatology(cube, np.concatenate([cube.year_days(y) for y in sorted(set(cube.year.tolist())) if y != tg]))
    for dn in P:
        pat_years = [y for y in P if y != dn]
        rng = np.random.default_rng(100 * tg + dn + 7)
        Xt, yt_ = _design(cube, P, "random", C, W, rng, pat_years)
        model = _fit(Xt, yt_)
        if a.paw_only:
            Q = {}
        else:
            if tg not in cal_random:                     # random-gap calibration does not depend on the donor
                cal_random[tg] = calib(P, "random", C, np.random.default_rng(tg), pat_years)
            cal = {"random": cal_random[tg], "block": calib(P, "block", C, rng, pat_years)}
            Q = {(s, lev): quantiles(*cal[s], lev) for s in cal for lev in LEVELS}
        td, dd = cube.year_days(tg), cube.year_days(dn)
        n = min(len(td), len(dd))
        td, dd = td[:n], dd[:n]
        truth = cube.OBS[:, :, td]
        rep = MK.replay(truth, MK.donor_outages(cube, dd))
        rp = MK.random_point(truth, int(rep.sum()), rng)
        for tm, m in [("random point", rp), ("replay", rep)]:
            av = np.zeros(cube.OBS.shape, bool)
            av[:, :, td] = truth & ~m
            F = features(cube, td, av, C, W)
            X, (l, j, t) = design_matrix(cube, F, m, td)
            y = cube.V[:, :, td][l, j, t]
            p = model.predict(X)
            err = np.abs(p - y)
            cl = classes(F, l, j, t)
            for (s, lev), (g, q) in Q.items():
                for variant, hw in [("global", np.full(len(err), g)), ("gap-aware", q[cl])]:
                    cov = err <= hw
                    base = dict(target=tg, donor=dn, test_mask=tm, calib=s, variant=variant, level=lev)
                    rows.append(dict(base, cls=-1, n=len(err), covered=int(cov.sum()), hw_sum=float(hw.sum())))
                    for c in range(8):
                        sel = cl == c
                        if sel.any():
                            rows.append(dict(base, cls=c, n=int(sel.sum()), covered=int(cov[sel].sum()),
                                             hw_sum=float(hw[sel].sum())))
            if paw is not None:
                FC, WP, lw, TAW = paw
                full_ok = truth.all(1)
                msk_any = m.any(1) & full_ok
                ls, ts = np.nonzero(msk_any)
                preds = {"boosted trees": p, "IDW anomaly": F["idwa"][l, j, t], "climatology": F["clim"][l, j, t]}
                Vt = cube.V[:, :, td]
                Dt = (np.clip(FC[:, :, None] - Vt, 0, None) * lw[None, :, None]).sum(1)
                for meth, pv in preds.items():
                  Vh = Vt.copy()
                  Vh[l, j, t] = pv
                  Dh = (np.clip(FC[:, :, None] - Vh, 0, None) * lw[None, :, None]).sum(1)
                  for mad in a.mads:
                    trig_t = Dt > mad * TAW[:, None]
                    trig_h = Dh > mad * TAW[:, None]
                    e = (Dh - Dt)[ls, ts]
                    tt, th = trig_t[ls, ts], trig_h[ls, ts]
                    prow.append(dict(target=tg, donor=dn, test_mask=tm, method=meth, mad=mad, n=len(e),
                                     dep_sse=float((e ** 2).sum()), dep_bias=float(e.sum()),
                                     wrong=int((tt != th).sum()), trig_days=int(tt.sum()),
                                     missed=int((tt & ~th).sum()), false=int((~tt & th).sum())))
        print(f"{tg}/{dn} done {time.time() - t0:.0f}s", flush=True)

if a.paw_only:
    D = pd.DataFrame(prow)
    D.to_csv(out / f"{a.network}_paw_sensitivity_rows.csv", index=False)
    s = D.groupby(["mad", "method", "test_mask"])[["n", "wrong", "trig_days", "missed", "false"]].sum()
    s["wrong_pct"] = 100 * s.wrong / s.n
    s["trigger_days_pct"] = 100 * s.trig_days / s.n
    s["missed_pct_of_triggers"] = 100 * s.missed / s.trig_days
    s = s[["wrong_pct", "trigger_days_pct", "missed_pct_of_triggers"]].round(2)
    s.to_csv(out / f"{a.network}_paw_sensitivity.csv")
    print(s.to_string())
    sys.exit(0)
R = pd.DataFrame(rows)
R.to_csv(out / f"{a.network}_gapaware_rows.csv.gz", index=False)
tot = R[R.cls == -1].groupby(["level", "calib", "variant", "test_mask"])[["covered", "n", "hw_sum"]].sum()
tot["coverage"] = tot.covered / tot.n
tot["mean_halfwidth"] = tot.hw_sum / tot.n
tot = tot[["coverage", "mean_halfwidth"]].round(4)
tot.to_csv(out / f"{a.network}_gapaware_summary.csv")
pr = R[(R.cls >= 0) & (R.test_mask == "replay") & (R.level == 95)].groupby(["calib", "variant", "cls"])[["covered", "n"]].sum()
pr["coverage"] = (pr.covered / pr.n).round(3)
pr.to_csv(out / f"{a.network}_gapaware_by_class.csv")
# range over pairs
pp = R[(R.cls == -1) & (R.level == 95)].assign(cvg=lambda x: x.covered / x.n)
rng_ = pp.groupby(["calib", "variant", "test_mask"]).cvg.agg(["min", "max"]).round(3)
rng_.to_csv(out / f"{a.network}_gapaware_range.csv")
print(tot, "\n", rng_, "\n", pr)
if prow:
    D = pd.DataFrame(prow).drop(columns="mad")
    D.to_csv(out / f"{a.network}_paw_rows.csv", index=False)
    s = D.groupby(["method", "test_mask"])[["dep_sse", "dep_bias", "n", "wrong", "trig_days", "missed", "false"]].sum()
    s["depletion_rmse_mm"] = np.sqrt(s.dep_sse / s.n)
    s["depletion_bias_mm"] = s.dep_bias / s.n
    s["wrong_pct"] = 100 * s.wrong / s.n
    s["trigger_days_pct"] = 100 * s.trig_days / s.n
    s["missed_pct_of_triggers"] = 100 * s.missed / s.trig_days
    s["false_pct_of_nontrigger"] = 100 * s["false"] / (s.n - s.trig_days)
    s = s[["depletion_rmse_mm", "depletion_bias_mm", "wrong_pct", "trigger_days_pct", "missed_pct_of_triggers",
           "false_pct_of_nontrigger"]].round(2)
    s.to_csv(out / f"{a.network}_paw_summary.csv")
    print(s, "\nTAW mm: median", np.median(paw[3]).round(0), "range", paw[3].min().round(0), paw[3].max().round(0))
