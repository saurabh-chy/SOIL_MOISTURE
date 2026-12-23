import pandas as pd, numpy as np
R = pd.read_pickle("pilot2.pkl")
order = ["boosted, trained on random","boosted, trained on block","boosted, trained on replay","IDW anomaly","climatology"]
def boot(x, f=np.mean, B=2000):
    x=np.asarray(x); b=[f(x[np.random.default_rng(i).integers(0,len(x),len(x))]) for i in range(B)]; return np.percentile(b,[2.5,97.5])
pp = R.assign(rmse=np.sqrt(R.sse/R.n), st_rmse=np.sqrt(R.st_sse/R.st_n), wrong_pct=100*R.wrong/R.st_n, missed_pct=100*R.missed_dry/R.dry_days.replace(0,np.nan))
print("== 1. RMSE (m3/m3), mean over 16 pairs")
print(pp.pivot_table(index="method", columns="test_mask", values="rmse").loc[order].round(4))
rp = pp[pp.test_mask=="replayed real outages"].pivot_table(index=["target","donor"], columns="method", values="rmse")
for s in ["block","replay"]:
    rel = rp[f"boosted, trained on {s}"]/rp["boosted, trained on random"]-1
    print(f"  trained on {s} vs random, under real outages: {rel.mean():+.1%} (95% CI {boot(rel)[0]:+.1%} to {boot(rel)[1]:+.1%}), better in {(rel<0).mean():.0%} of pairs")
rel = rp["boosted, trained on replay"]/rp["IDW anomaly"]-1
print(f"  replay-trained boosted vs IDW anomaly: {rel.mean():+.1%}, better in {(rel<0).mean():.0%} of pairs")
rnd = pp[pp.test_mask=="random point"].pivot_table(index=["target","donor"], columns="method", values="rmse")
gap = lambda s: (rp[f"boosted, trained on {s}"]/rnd["boosted, trained on random"]).mean()
print(f"  error under real outages / random-point error of the standard model: random-trained {gap('random'):.1f}x, replay-trained {gap('replay'):.1f}x")
print("\n== 2. Root-zone storage 0-150 cm (station-days with >=1 depth reconstructed)")
print(pp.pivot_table(index="method", columns="test_mask", values=["st_rmse","st_bias","wrong_pct","missed_pct"]).loc[order].round(1))
print("  station-days scored per pair (median):", int(pp.groupby(["test_mask"]).st_n.median().iloc[0]), int(pp.groupby(["test_mask"]).st_n.median().iloc[1]))
b = pp[pp.method.str.startswith("boosted")]
print("\n== 3. Conformal coverage (nominal 80% / 95%)")
print(b.pivot_table(index="method", columns="test_mask", values=["cov80","cov95","q95"]).round(3))
c = b[(b.test_mask=="replayed real outages")].groupby("method").cov95.agg(["mean","min","max"]); print(c.round(3))
