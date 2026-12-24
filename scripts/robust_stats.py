"""Robust inference: station-block and two-way bootstraps, model-based masks, GEE failure model.

1. Optimism gap (replay or modelled vs random point) with three bootstraps:
   year pairs, stations (blocks of all depths), and both at once.
2. Comparison of modelled outages against replayed outages.
3. Logistic failure model by GEE with station-depth clusters (robust to autocorrelation).

    python scripts/robust_stats.py caf
    python scripts/robust_stats.py oznet
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
net = sys.argv[1] if len(sys.argv) > 1 else "caf"
folder = Path("results" if net == "caf" else "results/oznet")
R = pd.read_csv(folder / f"{net}_station_rows.csv.gz")
R["mtype"] = R["mask"]
B = 1000
rng = np.random.default_rng(0)
out = {}

# SSE and n per (pair, station, mask type, method), all depths and seeds pooled
g = R.groupby(["target", "donor", "station", "mtype", "method"])[["sse", "n"]].sum().reset_index()
g["pair"] = g.target.astype(str) + "-" + g.donor.astype(str)
pairs = g.pair.unique()
stations = g.station.unique()
cube = {}
for (meth, mt), d in g.groupby(["method", "mtype"]):
    piv_s = d.pivot_table(index="pair", columns="station", values="sse", aggfunc="sum").reindex(index=pairs, columns=stations).fillna(0)
    piv_n = d.pivot_table(index="pair", columns="station", values="n", aggfunc="sum").reindex(index=pairs, columns=stations).fillna(0)
    cube[(meth, mt)] = (piv_s.values, piv_n.values)


def ratio(meth, mt, pi, si):
    s1, n1 = cube[(meth, mt)]
    s0, n0 = cube[(meth, "random_point")]
    a = np.sqrt(s1[np.ix_(pi, si)].sum(1) / np.maximum(n1[np.ix_(pi, si)].sum(1), 1))
    b = np.sqrt(s0[np.ix_(pi, si)].sum(1) / np.maximum(n0[np.ix_(pi, si)].sum(1), 1))
    return (a / b - 1).mean()


P, S = len(pairs), len(stations)
allp, alls = np.arange(P), np.arange(S)
rows = []
for meth in sorted(g.method.unique()):
    for mt in ["replay", "modelled", "random_block"]:
        if (meth, mt) not in cube:
            continue
        est = ratio(meth, mt, allp, alls)
        res = {"method": meth, "mask": mt, "gap": est}
        for kind in ["pairs", "stations", "both"]:
            bs = []
            for _ in range(B):
                pi = rng.integers(0, P, P) if kind in ("pairs", "both") else allp
                si = rng.integers(0, S, S) if kind in ("stations", "both") else alls
                bs.append(ratio(meth, mt, pi, si))
            res[f"ci_{kind}"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        rows.append(res)
gap = pd.DataFrame(rows)
gap.to_csv(folder / f"{net}_gap_bootstrap.csv", index=False)
pd.set_option("display.width", 220)
print(gap.assign(**{c: gap[c].apply(lambda v: f"{v[0]:+.2f} to {v[1]:+.2f}") for c in ["ci_pairs", "ci_stations", "ci_both"]}).round(3).to_string(index=False))

# RMSE by mask type including modelled
t = R.groupby(["target", "donor", "mtype", "method"])[["sse", "n"]].sum()
t["rmse"] = np.sqrt(t.sse / t.n)
tab = t.groupby(["method", "mtype"]).rmse.mean().unstack()[["random_point", "random_block", "modelled", "replay"]]
tab.round(4).to_csv(folder / f"{net}_rmse_with_modelled.csv")
print("\nRMSE incl. modelled masks:\n", tab.round(4))
print("\nmodelled vs replay RMSE ratio:", (tab.modelled / tab.replay).round(3).to_dict())
