import pandas as pd, numpy as np
from scipy.stats import kendalltau
R = pd.read_pickle("mask_results.pkl")
print("pairs:", R.groupby(["target","donor"]).ngroups, " masked cells per pair (replay): median", int(R[(R["mask"]=="replay")&(R.method=="IDW")].groupby(["target","donor"]).n.sum().median()))
print("missing rate of replay masks: %.2f-%.2f" % (R.missrate.min(), R.missrate.max()))
# RMSE per pair x mask x method (pool depths); random masks averaged over seeds
g = R.groupby(["target","donor","mask","method"]).agg(sse=("sse","sum"), n=("n","sum")).reset_index()
g["rmse"] = np.sqrt(g.sse/g.n)
tab = g.groupby(["mask","method"]).rmse.mean().unstack(0)[["random_point","random_block","replay"]]
print("\nMean RMSE (m3/m3) across 16 year pairs:\n", tab.round(4))
p = g.pivot_table(index=["target","donor","method"], columns="mask", values="rmse").reset_index()
p["gap_abs"] = p.replay - p.random_point; p["gap_rel"] = p.gap_abs/p.random_point
s = p.groupby("method").agg(gap_abs=("gap_abs","mean"), gap_rel=("gap_rel","mean"), pairs_positive=("gap_abs", lambda x:(x>0).mean()))
print("\nOptimism gap (replay minus random point):\n", s.round(3))
# bootstrap over pairs
rng=np.random.default_rng(0)
for m, d in p.groupby("method"):
    b=[d.gap_rel.sample(len(d), replace=True, random_state=i).mean() for i in range(2000)]
    print(f"  {m:14s} rel gap {d.gap_rel.mean():.2f}  95% CI {np.percentile(b,2.5):.2f} to {np.percentile(b,97.5):.2f}")
# rankings
print("\nRanking (1=best) by mask:")
print(tab.rank().astype(int))
taus=[]
for (tg,dn), d in p.groupby(["target","donor"]):
    taus.append(kendalltau(d.random_point, d.replay).statistic)
print("Kendall tau random_point vs replay, per pair: mean %.2f, share of pairs with tau<0.7: %.2f" % (np.nanmean(taus), np.mean(np.array(taus)<0.7)))
print("best method per pair under random_point:", p.loc[p.groupby(['target','donor']).random_point.idxmin()].method.value_counts().to_dict())
print("best method per pair under replay:", p.loc[p.groupby(['target','donor']).replay.idxmin()].method.value_counts().to_dict())
# by depth
gd = R.groupby(["mask","method","depth"]).agg(sse=("sse","sum"), n=("n","sum")).reset_index(); gd["rmse"]=np.sqrt(gd.sse/gd.n)
print("\nRMSE by depth, boosted trees & IDW:\n", gd[gd.method.isin(["boosted trees","IDW","persistence"])].pivot_table(index=["method","depth"], columns="mask", values="rmse")[["random_point","random_block","replay"]].round(4))
p.to_pickle("pairs.pkl"); g.to_pickle("g.pkl"); gd.to_pickle("gd.pkl")
