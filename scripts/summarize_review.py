"""Summaries of the review analyses (spatially shuffled replay; installation definition at Cook Farm).
Writes results/review/shuffle_summary.csv and results/review/installation_summary.csv
"""
import glob
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

FAST = ["climatology", "persistence", "IDW", "IDW anomaly", "kriging", "boosted trees"]


def pairs(files):
    R = pd.concat([pd.read_csv(f) for f in files])
    R = R[R.method.isin(FAST)]
    g = R.groupby(["target", "donor", "mask", "method"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
    g["rmse"] = np.sqrt(g.sse / g.n)
    return g.pivot_table(index=["target", "donor", "method"], columns="mask", values="rmse").reset_index()


out = []
for net, lab in [("caf", "Cook Farm"), ("oznet", "OZNET")]:
    p = pairs(glob.glob(f"results/review/{net}_shuffle_rows_*.csv"))
    for m, d in p.groupby("method"):
        out.append(dict(network=lab, method=m, rmse_point=d.random_point.mean(), rmse_block=d.random_block.mean(),
                        rmse_shuffled=d.shuffled_replay.mean(), rmse_replay=d.replay.mean(),
                        shuffled_vs_block=(d.shuffled_replay / d.random_block - 1).mean(),
                        replay_vs_shuffled=(d.replay / d.shuffled_replay - 1).mean(),
                        replay_worse_than_shuffled_pairs=(d.replay > d.shuffled_replay).mean()))
S = pd.DataFrame(out)
S.round(4).to_csv("results/review/shuffle_summary.csv", index=False)
print(S.round(3).to_string(index=False))

rows = []
for lab, files in [("first valid reading onward (main)", glob.glob("results/rows_201?.csv")),
                   ("first to last valid reading", glob.glob("results/review/caf_inst-lastvalid_rows_*.csv"))]:
    p = pairs(files)
    taus = [kendalltau(q.random_point.rank(), q.replay.rank())[0] for _, q in p.groupby(["target", "donor"])]
    for m, d in p.groupby("method"):
        rows.append(dict(definition=lab, method=m, rmse_point=d.random_point.mean(), rmse_replay=d.replay.mean(),
                         gap=(d.replay / d.random_point - 1).mean(), tau_fast_methods=np.mean(taus)))
I = pd.DataFrame(rows)
I.round(4).to_csv("results/review/installation_summary.csv", index=False)
print(I.round(3).to_string(index=False))
