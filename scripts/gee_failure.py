"""Failure model with cluster-robust inference (GEE, clusters = station x depth sensors).

Daily failure states are strongly autocorrelated, so ordinary logistic p-values are too small.
GEE with an independence working correlation and robust (sandwich) standard errors gives valid
inference for the population-averaged effects. Wald tests per factor group.

    python scripts/gee_failure.py caf
    python scripts/gee_failure.py oznet
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
net = sys.argv[1] if len(sys.argv) > 1 else "caf"
if net == "caf":
    from failmask.caf import load_caf
    cube, years, folder = load_caf("data/raw/caf"), None, Path("results")
else:
    from failmask.ismn_net import load_ismn_network
    cube, years, folder = load_ismn_network("data/raw/oznet"), (2006, 2010), Path("results/oznet")
keep = np.ones(len(cube.dates), bool) if years is None else (cube.year >= years[0]) & (cube.year <= years[1])
keep &= (np.arange(len(cube.dates)) % 7 == 0)                       # weekly thinning eases autocorrelation and size
rec = []
for i in range(cube.V.shape[0]):
    for j in range(cube.V.shape[1]):
        m = cube.INST[i, j] & keep
        if m.sum() == 0:
            continue
        rec.append(pd.DataFrame({"sensor": f"{cube.locs[i]}_{j}", "loc": cube.locs[i], "depth": cube.depth_labels[j],
                                 "version": cube.version[i, j], "date": cube.dates[m], "y": (~cube.OBS[i, j, m]).astype(int),
                                 "VW": cube.V[i, j, m]}))
L = pd.concat(rec, ignore_index=True)
obs = L[L.y == 0]
net_mean = obs.groupby(["date", "depth"]).VW.mean().rename("net").reset_index()
L = L.merge(net_mean, on=["date", "depth"], how="left")
L["doy"] = L.date.dt.dayofyear
L = L.join(L.groupby(["depth", "doy"]).net.mean().rename("clim"), on=["depth", "doy"])
L["wet_z"] = (L.net - L.clim)
L = L.dropna(subset=["wet_z"])
L["wet_z"] = (L.wet_z - L.wet_z.mean()) / L.wet_z.std()
L["month"] = L.date.dt.month.astype(str)
L["year"] = L.date.dt.year.astype(str)
terms = ["C(month)", "C(year)", "C(depth)", "wet_z"]
if L.version.nunique() > 1:
    terms.append("C(version)")
f = "y ~ " + " + ".join(terms)
mod = smf.gee(f, groups="sensor", data=L, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
res = {"n_obs": int(len(L)), "n_sensors": int(L.sensor.nunique()), "wald": {}}
names = mod.params.index
for t in terms:
    key = t.replace("C(", "").replace(")", "")
    idx = [k for k, nm in enumerate(names) if nm.startswith(t)] if t.startswith("C(") else [list(names).index(t)]
    R = np.zeros((len(idx), len(names)))
    for r, k in enumerate(idx):
        R[r, k] = 1
    w = mod.wald_test(R, scalar=True)
    res["wald"][key] = [float(w.statistic), int(len(idx)), float(w.pvalue)]
ci = np.exp(mod.conf_int().loc["wet_z"])
res["wetness_OR"] = [float(np.exp(mod.params["wet_z"])), float(ci[0]), float(ci[1])]
(folder / f"{net}_gee_failure.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
