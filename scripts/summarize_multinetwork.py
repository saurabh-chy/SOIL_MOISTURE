"""Combine the multi-network results with Cook Farm and OZNET, and test whether a network's own outage
statistics predict its optimism gap.

    python scripts/summarize_multinetwork.py
Writes results/multi/summary_networks.csv, results/multi/gap_prediction.csv and prints both.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("results/multi")
FAST = ["climatology", "persistence", "IDW anomaly", "boosted trees", "kriging"]


def gaps(R):
    R = R[R.method.isin(FAST)]
    g = R.groupby(["method", "mask"])[["sse", "n"]].sum()
    rm = np.sqrt(g.sse / g.n).unstack("mask")
    rm["gap"] = rm["replay"] / rm["random_point"] - 1
    # ranking agreement per pair: Kendall tau between random point and replay method rankings
    p = R.groupby(["target", "donor", "method", "mask"])[["sse", "n"]].sum()
    p = np.sqrt(p.sse / p.n).unstack("mask").reset_index()
    taus = []
    for _, d in p.groupby(["target", "donor"]):
        if len(d) >= 3:
            taus.append(stats.kendalltau(d.random_point, d.replay).statistic)
    return rm, float(np.nanmean(taus))


rows = []
# Cook Farm and OZNET from the main analysis
for net, cen, rf in [("Cook Farm", "results/caf_census.json", "results/rows_*.csv"),
                     ("OZNET", "results/oznet_census.json", "results/oznet/rows_*.csv")]:
    c = json.load(open(cen))
    R = pd.concat([pd.read_csv(f) for f in glob.glob(rf) if "grin" not in f])
    rm, tau = gaps(R)
    rows.append(dict(network=net, stations=42 if net == "Cook Farm" else 38, window="2011-2015" if net == "Cook Farm" else "2006-2010",
                     missing_share=c["missing_share"], median_outage_days=c["median_outage_days"],
                     share_long=c["share_missing_days_in_outages_over_30d"], p_mm=c["p_miss_given_miss"],
                     p_mo=c["p_miss_given_ok"], all_depths=c["all_depths_given_any"],
                     all_depths_indep=c["all_depths_given_any_if_independent"], tau=tau,
                     **{f"gap_{m}": rm.loc[m, "gap"] for m in rm.index},
                     **{f"rmse_point_{m}": rm.loc[m, "random_point"] for m in rm.index},
                     **{f"rmse_replay_{m}": rm.loc[m, "replay"] for m in rm.index}))
for f in sorted(glob.glob(str(OUT / "*_census.json"))):
    c = json.load(open(f))
    if "skipped" in c:
        print("skipped:", c["network"], c["skipped"])
        continue
    rf = OUT / f"{c['network']}_rows.csv"
    if not rf.exists():
        continue
    rm, tau = gaps(pd.read_csv(rf))
    rows.append(dict(network=c["network"], stations=c["stations"], window=f"{c['window'][0]}-{c['window'][-1]}",
                     missing_share=c["missing_share"], median_outage_days=c["median_outage_days"],
                     share_long=c["share_missing_days_in_outages_over_30d"], p_mm=c["p_miss_given_miss"],
                     p_mo=c["p_miss_given_ok"],
                     all_depths=c["all_depths_given_any"] if len(c["slots"]) > 1 else np.nan,
                     all_depths_indep=c["all_depths_given_any_if_independent"] if len(c["slots"]) > 1 else np.nan,
                     tau=tau, neighbour_km=c.get("median_neighbour_km"), n_slots=len(c["slots"]),
                     **{f"gap_{m}": rm.loc[m, "gap"] for m in rm.index},
                     **{f"rmse_point_{m}": rm.loc[m, "random_point"] for m in rm.index},
                     **{f"rmse_replay_{m}": rm.loc[m, "replay"] for m in rm.index}))
S = pd.DataFrame(rows)
S.to_csv(OUT / "summary_networks.csv", index=False)
show = ["network", "stations", "window", "missing_share", "median_outage_days", "share_long", "p_mm", "all_depths",
        "tau", "gap_climatology", "gap_IDW anomaly", "gap_kriging", "gap_boosted trees", "gap_persistence"]
pd.set_option("display.width", 220)
print(S[[c for c in show if c in S]].round(3).to_string(index=False))

# does a network's outage record predict its optimism gap?
pred = []
X = {"share of missing days in outages > 30 d": S.share_long, "median outage (log days)": np.log(S.median_outage_days),
     "missing share": S.missing_share, "all depths fail together": S.all_depths}
for m in ["IDW anomaly", "climatology", "boosted trees", "persistence"]:
    y = np.log1p(S[f"gap_{m}"])
    for name, x in X.items():
        ok = ~(x.isna() | y.isna())
        if ok.sum() < 5:
            continue
        r = stats.spearmanr(x[ok], y[ok])
        # leave-one-network-out prediction of the gap from a one-predictor linear fit
        err, base = [], []
        idx = np.flatnonzero(ok)
        for i in idx:
            tr = [k for k in idx if k != i]
            b = np.polyfit(x.iloc[tr], y.iloc[tr], 1)
            err.append(np.expm1(np.polyval(b, x.iloc[i])) - np.expm1(y.iloc[i]))
            base.append(np.expm1(y.iloc[tr].mean()) - np.expm1(y.iloc[i]))   # baseline: mean of the other networks
        err, base = np.array(err), np.array(base)
        pred.append(dict(method=m, predictor=name, n=int(ok.sum()), spearman=r.statistic, p=r.pvalue,
                         lono_mae_gap=float(np.mean(np.abs(err))), lono_rmse_gap=float(np.sqrt(np.mean(err ** 2))),
                         baseline_mae_gap=float(np.mean(np.abs(base))), baseline_rmse_gap=float(np.sqrt(np.mean(base ** 2)))))
P = pd.DataFrame(pred)
P.to_csv(OUT / "gap_prediction.csv", index=False)
print("\n", P.round(3).to_string(index=False))
for m in ["IDW anomaly", "climatology", "boosted trees", "persistence", "kriging"]:
    col = f"gap_{m}"
    if col in S:
        v = S[col].dropna()
        print(f"{m}: gap positive in {(v > 0).sum()}/{len(v)} networks; median {v.median():+.0%}")
print("Kendall tau below 0.7 in", (S.tau < 0.7).sum(), "of", S.tau.notna().sum(), "networks")
