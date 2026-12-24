"""Failure census and logistic failure model for any network cube (RQ1).

Usage:
    python scripts/failure_census.py --network caf   --raw data/raw/caf
    python scripts/failure_census.py --network oznet --raw data/raw/oznet --years 2006 2010
Writes results/<network>_census.json and prints the report.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def load(network, raw):
    if network == "caf":
        from failmask.caf import load_caf
        return load_caf(raw)
    from failmask.ismn_net import load_ismn_network
    return load_ismn_network(raw)


def runs(m):
    out, c = [], 0
    for v in m:
        if v:
            c += 1
        elif c:
            out.append(c); c = 0
    if c:
        out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", choices=["caf", "oznet"], required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--years", nargs=2, type=int, default=None, help="first and last year to include")
    ap.add_argument("--out", default="results")
    ap.add_argument("--sample", type=int, default=120000)
    a = ap.parse_args()
    cube = load(a.network, a.raw)
    keep = np.ones(len(cube.dates), bool)
    if a.years:
        keep = (cube.year >= a.years[0]) & (cube.year <= a.years[1])
    n_loc, n_dep, _ = cube.V.shape
    rec = []
    for i in range(n_loc):
        for j in range(n_dep):
            m = cube.INST[i, j] & keep
            if m.sum() == 0:
                continue
            rec.append(pd.DataFrame({"loc": cube.locs[i], "depth": cube.depth_labels[j], "version": cube.version[i, j],
                                     "date": cube.dates[m], "miss": ~cube.OBS[i, j, m], "VW": cube.V[i, j, m],
                                     "li": i, "j": j}))
    L = pd.concat(rec, ignore_index=True).sort_values(["loc", "depth", "date"])
    res = {"network": a.network, "years": a.years, "missing_share": float(L.miss.mean())}
    rl = np.concatenate([runs(g.miss.values) for _, g in L.groupby(["loc", "depth"])])
    res.update(outages=int(len(rl)), median_outage_days=float(np.median(rl)), p90_outage_days=float(np.percentile(rl, 90)),
               share_missing_days_in_outages_over_30d=float(rl[rl > 30].sum() / rl.sum()))
    L["lag"] = L.groupby(["loc", "depth"]).miss.shift(1)
    p = L.dropna(subset=["lag"])
    res.update(p_miss_given_miss=float(p[p.lag == True].miss.mean()), p_miss_given_ok=float(p[p.lag == False].miss.mean()))
    w = L.pivot_table(index=["loc", "date"], columns="depth", values="miss", aggfunc="first").dropna()
    k = w.sum(axis=1)
    pr = w.mean().values
    res.update(all_depths_given_any=float((k == w.shape[1]).sum() / (k > 0).sum()),
               all_depths_given_any_if_independent=float(np.prod(pr) / (1 - np.prod(1 - pr))))
    day = L.groupby("date").miss.mean()
    res.update(days=int(len(day)), days_over_90pct_missing=int((day > 0.9).sum()))
    L["month"] = L.date.dt.month
    L["year"] = L.date.dt.year
    bm = L.groupby("month").miss.mean()
    by = L.groupby("year").miss.mean()
    bl = L.groupby("loc").miss.mean()
    res.update(month_min=[int(bm.idxmin()), float(bm.min())], month_max=[int(bm.idxmax()), float(bm.max())],
               year_min=[int(by.idxmin()), float(by.min())], year_max=[int(by.idxmax()), float(by.max())],
               station_min=float(bl.min()), station_max=float(bl.max()),
               by_depth=L.groupby("depth").miss.mean().round(3).to_dict(),
               by_version=L.groupby("version").miss.mean().round(3).to_dict())
    # wetness anomaly from the network mean of recorded sensors at the same depth
    obs = L[~L.miss]
    net = obs.groupby(["date", "depth"]).VW.mean().rename("net").reset_index()
    L = L.merge(net, on=["date", "depth"], how="left")
    L["doy"] = L.date.dt.dayofyear
    L = L.join(L.groupby(["depth", "doy"]).net.mean().rename("clim"), on=["depth", "doy"])
    L["wet"] = L.net - L.clim
    M = L.dropna(subset=["wet"]).copy()
    S = M.sample(min(a.sample, len(M)), random_state=1)
    S["wet_z"] = (S.wet - S.wet.mean()) / S.wet.std()
    S["y"] = S.miss.astype(int)
    for c in ["month", "year", "depth", "loc", "version"]:
        S[c] = S[c].astype(str)
    terms = {"month": "C(month)", "year": "C(year)", "depth": "C(depth)", "station": "C(loc)", "wetness": "wet_z"}
    if S.version.nunique() > 1:
        terms["sensor type"] = "C(version)"
    full = smf.logit("y ~ " + "+".join(terms.values()), S).fit(disp=0, maxiter=300)
    null = smf.logit("y ~ 1", S).fit(disp=0)
    res["lr_full_vs_null"] = [float(2 * (full.llf - null.llf)), int(full.df_model)]
    res["lr_drop_one"] = {}
    for name, t in terms.items():
        red = smf.logit("y ~ " + "+".join(x for x in terms.values() if x != t), S).fit(disp=0, maxiter=300)
        lr = 2 * (full.llf - red.llf)
        df = full.df_model - red.df_model
        res["lr_drop_one"][name] = [float(lr), int(df), float(stats.chi2.sf(lr, df))]
    ci = np.exp(full.conf_int().loc["wet_z"])
    res["wetness_OR"] = [float(np.exp(full.params["wet_z"])), float(ci[0]), float(ci[1])]
    Path(a.out).mkdir(exist_ok=True)
    f = Path(a.out) / f"{a.network}_census.json"
    f.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
