"""Node influence (E5): how much does losing one station raise reconstruction error elsewhere?

For each target/donor pair under replayed outages, every station is removed in turn for the
whole target year (on top of the real outage pattern). The extra squared error at the *other*
stations' masked cells, relative to the baseline, is that station's influence. Methods:
IDW anomaly and residual kriging (both use neighbours directly).

    python scripts/node_influence.py --network caf
    python scripts/node_influence.py --network oznet --raw data/raw/oznet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask import masks as MK  # noqa: E402
from failmask.features import climatology, features, idw_weights  # noqa: E402
from failmask.kriging import ResidualKriging, fit_variograms  # noqa: E402

NET = {"caf": dict(raw="data/raw/caf", targets=[2012, 2013, 2014, 2015], pool=[2011, 2012, 2013, 2014, 2015]),
       "oznet": dict(raw="data/raw/oznet", targets=[2007, 2008, 2009, 2010], pool=[2006, 2007, 2008, 2009, 2010])}


def gini(x):
    x = np.sort(np.clip(np.asarray(x, float), 0, None))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else 0.0


ap = argparse.ArgumentParser()
ap.add_argument("--network", choices=list(NET), default="caf")
ap.add_argument("--raw", default=None)
a = ap.parse_args()
cfg = NET[a.network]
if a.network == "caf":
    from failmask.caf import load_caf
    cube = load_caf(a.raw or cfg["raw"])
else:
    from failmask.ismn_net import load_ismn_network
    cube = load_ismn_network(a.raw or cfg["raw"])
out = Path("results" if a.network == "caf" else "results/oznet")
W = idw_weights(cube.XY)
n_loc = cube.V.shape[0]
years = sorted(set(cube.year.tolist()))
rows = []
for tg in cfg["targets"]:
    C = climatology(cube, np.concatenate([cube.year_days(y) for y in years if y != tg]))
    kr = ResidualKriging(cube, C, fit_variograms(cube, np.concatenate([cube.year_days(y) for y in years if y != tg]), C))
    for dn in [y for y in cfg["pool"] if y != tg]:
        td, dd = cube.year_days(tg), cube.year_days(dn)
        n = min(len(td), len(dd))
        td, dd = td[:n], dd[:n]
        truth = cube.OBS[:, :, td]
        m = MK.replay(truth, MK.donor_outages(cube, dd))
        l, j, t = np.nonzero(m)
        y = cube.V[:, :, td][l, j, t]
        av = np.zeros(cube.OBS.shape, bool)
        av[:, :, td] = truth & ~m
        base = {"IDW anomaly": features(cube, td, av, C, W)["idwa"][l, j, t], "kriging": kr.predict(td, av)[0][l, j, t]}
        for i in range(n_loc):
            if not truth[i].any():
                continue
            av2 = av.copy()
            av2[i] = False
            other = l != i
            p2 = {"IDW anomaly": features(cube, td, av2, C, W)["idwa"][l, j, t], "kriging": kr.predict(td, av2)[0][l, j, t]}
            for meth in base:
                rows.append(dict(target=tg, donor=dn, station=cube.locs[i], method=meth,
                                 sse_base=float(((base[meth] - y)[other] ** 2).sum()),
                                 sse_drop=float(((p2[meth] - y)[other] ** 2).sum())))
        print(f"{tg}/{dn} done", flush=True)
R = pd.DataFrame(rows)
R.to_csv(out / f"{a.network}_node_influence_rows.csv", index=False)
g = R.groupby(["method", "station"])[["sse_base", "sse_drop"]].sum()
g["influence"] = g.sse_drop / g.sse_base - 1
summ = []
for meth, d in g.groupby(level=0):
    inf = d.influence.clip(lower=0).sort_values(ascending=False)
    top = inf.head(max(1, round(0.2 * len(inf)))).sum() / inf.sum()
    summ.append(dict(method=meth, gini=gini(inf.values), top20_share=float(top), max_influence=float(inf.iloc[0]),
                     median_influence=float(d.influence.median()), top_station=inf.index[0][1]))
S = pd.DataFrame(summ)
g.reset_index().to_csv(out / f"{a.network}_node_influence.csv", index=False)
S.to_csv(out / f"{a.network}_node_influence_summary.csv", index=False)
print(S.round(3).to_string(index=False))
