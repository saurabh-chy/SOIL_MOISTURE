"""Summarise results/rows_*.csv into the tables used in the paper.

Writes results/table_rmse.csv, results/table_gap.csv, results/table_rank.csv, results/table_depth.csv
and prints a short report.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
# rows_<year>.csv plus optional extra-method files rows_<year>_<tag>.csv
files = sorted(f for f in glob.glob(str(out / "rows_*.csv")) if Path(f).stem.split("_")[1].isdigit())
R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
MASKS = ["random_point", "random_block", "replay"]


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return np.percentile(b, [2.5, 97.5])


# RMSE per year pair (random masks pooled over seeds), then averaged over pairs
g = R.groupby(["target", "donor", "mask", "method"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
g["rmse"] = np.sqrt(g.sse / g.n)
tab = g.groupby(["method", "mask"]).rmse.mean().unstack()[MASKS].sort_values("replay")
tab.round(4).to_csv(out / "table_rmse.csv")
print(f"{g.groupby(['target', 'donor']).ngroups} year pairs; replay masks cover "
      f"{R.missrate.min():.0%}-{R.missrate.max():.0%} of recorded cells\n")
print("Mean RMSE (m3/m3):\n", tab.round(4), "\n")

p = g.pivot_table(index=["target", "donor", "method"], columns="mask", values="rmse").reset_index()
rows = []
for m, d in p.groupby("method"):
    rel = d.replay / d.random_point - 1
    blk = d.replay / d.random_block - 1
    lo, hi = boot_ci(rel)
    rows.append(dict(method=m, gap_vs_point=rel.mean(), ci_lo=lo, ci_hi=hi, worse_pairs=(rel > 0).mean(),
                     gap_vs_block=blk.mean(), ratio=(d.replay / d.random_point).mean()))
gap = pd.DataFrame(rows).set_index("method").loc[tab.index]
gap.round(3).to_csv(out / "table_gap.csv")
print("Optimism gap (replay vs random point / vs random block):\n", gap.round(3), "\n")

rank = tab.rank().astype(int)
rank.to_csv(out / "table_rank.csv")
taus = [kendalltau(d.random_point, d.replay).statistic for _, d in p.groupby(["target", "donor"])]
print("Ranks (1 = best):\n", rank)
print(f"Kendall tau random_point vs replay: mean {np.mean(taus):.2f}; share of pairs < 0.7: "
      f"{np.mean(np.array(taus) < 0.7):.0%}")
for msk in ["random_point", "replay"]:
    best = p.loc[p.groupby(["target", "donor"])[msk].idxmin()].method.value_counts().to_dict()
    print(f"  best method per pair under {msk}: {best}")

gd = R.groupby(["method", "mask", "depth"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
gd["rmse"] = np.sqrt(gd.sse / gd.n)
dep = gd.pivot_table(index=["method", "depth"], columns="mask", values="rmse")[MASKS]
dep["gap_vs_point"] = dep.replay / dep.random_point - 1
dep.round(4).to_csv(out / "table_depth.csv")

if "cov95" in R:
    k = R[R.method == "kriging"].groupby("mask").agg(c=("cov95", "sum"), n=("n", "sum"))
    print("\nKriging native 95% interval coverage:\n", (k.c / k.n).round(3))
