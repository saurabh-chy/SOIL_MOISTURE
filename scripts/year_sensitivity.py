"""Year-dependence sensitivity of the optimism gap and rankings (reviewer request).

The 16 target/donor pairs reuse five calendar years. Here the gap (mean over pairs of
RMSE_replay / RMSE_random_point - 1) and Kendall's tau are recomputed (a) per target year,
(b) leaving out each target year, (c) leaving out each donor year and (d) leaving out each
calendar year wherever it appears (as target or donor).
Output: results/<net>_year_sensitivity.csv and results/year_sensitivity_summary.csv
"""
import glob
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

def pair_table(folder):
    R = pd.concat([pd.read_csv(f) for f in glob.glob(f"{folder}/rows_*.csv")])
    g = R.groupby(["target", "donor", "mask", "method"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
    g["rmse"] = np.sqrt(g.sse / g.n)
    return g.pivot_table(index=["target", "donor", "method"], columns="mask", values="rmse").reset_index()

def summarise(p):
    gap = (p.replay / p.random_point - 1).groupby(p.method).mean()
    taus = []
    for (t, d), q in p.groupby(["target", "donor"]):
        taus.append(kendalltau(q.random_point.rank(), q.replay.rank())[0])
    return gap, np.mean(taus)

rows = []
for net, folder in [("Cook Farm", "results"), ("OZNET", "results/oznet")]:
    p = pair_table(folder)
    years = sorted(set(p.target) | set(p.donor))
    gap, tau = summarise(p)
    rows.append(dict(network=net, scheme="all pairs", left_out="-", pairs=p.groupby(["target", "donor"]).ngroups, tau=tau, **{f"gap_{m}": v for m, v in gap.items()}))
    for scheme, keep in [("target year only", lambda q, y: q.target == y),
                         ("leave target out", lambda q, y: q.target != y),
                         ("leave donor out", lambda q, y: q.donor != y),
                         ("leave calendar year out", lambda q, y: (q.target != y) & (q.donor != y))]:
        for y in years:
            q = p[keep(p, y)]
            if q.empty:
                continue
            gap, tau = summarise(q)
            rows.append(dict(network=net, scheme=scheme, left_out=y, pairs=q.groupby(["target", "donor"]).ngroups, tau=tau, **{f"gap_{m}": v for m, v in gap.items()}))
T = pd.DataFrame(rows)
T.to_csv("results/year_sensitivity.csv", index=False)
gcols = [c for c in T.columns if c.startswith("gap_")]
S = T[T.scheme != "all pairs"].groupby(["network", "scheme"])[gcols + ["tau"]].agg(["min", "max"])
S.to_csv("results/year_sensitivity_summary.csv")
pd.set_option("display.width", 250)
print(T[T.scheme == "all pairs"].round(3).to_string(index=False))
print((S * 1).round(3).to_string())
