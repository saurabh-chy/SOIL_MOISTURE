"""Official GRIN (authors' code, 50 epochs, local GPU) vs the paper's GRIN-style re-implementation.

Reads results/grin_official/{caf,oznet}/rows_*_grin_official.csv (from scripts/run_grin_official.py)
and the GRIN-style rows, writes results/grin_official/comparison.csv.
Kept out of results/rows_*.csv on purpose, so the main tables are unchanged.
"""
import glob
import numpy as np
import pandas as pd

def boot_ci(x, B=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    return np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)], [2.5, 97.5])

out = []
for net, main, off in [("Cook Farm", "results", "results/grin_official/caf"),
                       ("OZNET", "results/oznet", "results/grin_official/oznet")]:
    R = pd.concat([pd.read_csv(f) for f in glob.glob(f"{main}/rows_*_grin.csv") + glob.glob(f"{off}/rows_*.csv")])
    g = R.groupby(["target", "donor", "mask", "method"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
    g["rmse"] = np.sqrt(g.sse / g.n)
    p = g.pivot_table(index=["target", "donor", "method"], columns="mask", values="rmse").reset_index()
    for m, d in p.groupby("method"):
        rel = d.replay / d.random_point - 1; lo, hi = boot_ci(rel)
        out.append(dict(network=net, method=m, pairs=len(d), rmse_random_point=d.random_point.mean(),
                        rmse_random_block=d.random_block.mean(), rmse_replay=d.replay.mean(),
                        gap_vs_point=rel.mean(), ci_lo=lo, ci_hi=hi, worse_pairs=(rel > 0).mean()))
T = pd.DataFrame(out)
T.round(4).to_csv("results/grin_official/comparison.csv", index=False)
print(T.round(4).to_string(index=False))
