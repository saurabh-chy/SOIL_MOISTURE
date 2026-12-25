"""Accuracy by season and by network wetness class (fast methods, same masks and seeds as the main run).

Season is the meteorological season of the day (hemisphere-adjusted: OZNET is southern).
Wetness class is the tercile (per depth) of the network wetness anomaly: the day's mean recorded water
content at that depth across stations minus its smoothed day-of-year mean, computed on the full record.

    python scripts/run_strata.py --network caf
    python scripts/run_strata.py --network oznet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask.experiment import run_target  # noqa: E402
from failmask.features import climatology  # noqa: E402

NET = {"caf": dict(raw="data/raw/caf", targets=[2012, 2013, 2014, 2015], pool=[2011, 2012, 2013, 2014, 2015],
                   south=False),
       "oznet": dict(raw="data/raw/oznet", targets=[2007, 2008, 2009, 2010], pool=[2006, 2007, 2008, 2009, 2010],
                     south=True)}
FAST = ["climatology", "persistence", "IDW anomaly", "kriging", "boosted trees"]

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

# season per day
month = pd.DatetimeIndex(cube.dates).month.values
north = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
         6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
south = {m: {"winter": "summer", "summer": "winter", "spring": "autumn", "autumn": "spring"}[s] for m, s in north.items()}
season = np.array([(south if cfg["south"] else north)[m] for m in month])

# network wetness anomaly per depth and day, then terciles per depth over the analysed pool years
all_days = np.concatenate([cube.year_days(y) for y in cfg["pool"]])
C = climatology(cube, all_days)
n_loc, n_dep, n_t = cube.V.shape
anom = np.full((n_dep, n_t), np.nan)
for t in all_days:
    o = cube.OBS[:, :, t]
    dev = np.where(o, cube.V[:, :, t] - C[:, :, cube.doy[t] - 1], np.nan)
    with np.errstate(all="ignore"):
        anom[:, t] = np.nanmean(dev, axis=0)
wet = np.full((n_dep, n_t), "", dtype=object)
for j in range(n_dep):
    v = anom[j, all_days]
    q1, q2 = np.nanquantile(v, [1 / 3, 2 / 3])
    wet[j, all_days] = np.where(v <= q1, "dry", np.where(v <= q2, "normal", "wet"))


def group_fn(days, j):
    return np.char.add(np.char.add(season[days].astype(str), "|"), wet[j, days].astype(str))


frames = [run_target(cube, tg, methods=FAST, pool=cfg["pool"], group_fn=group_fn) for tg in cfg["targets"]]
R = pd.concat(frames, ignore_index=True)
R[["season", "wetness"]] = R.group.str.split("|", expand=True)
R.to_csv(out / f"{a.network}_strata_rows.csv.gz", index=False)


def table(by):
    g = R.groupby(["method", "mask", by])[["sse", "n"]].sum()
    rm = np.sqrt(g.sse / g.n).unstack("mask")
    rm["gap"] = rm["replay"] / rm["random_point"] - 1
    share = R[R["mask"] == "replay"].groupby(by).n.sum() / R[R["mask"] == "replay"].n.sum()
    return rm.round(4), share.round(3)


for by in ["season", "wetness"]:
    t, share = table(by)
    t.to_csv(out / f"{a.network}_rmse_by_{by}.csv")
    share.to_csv(out / f"{a.network}_replay_share_by_{by}.csv")
    print(f"\n== {a.network} by {by} ==\nshare of replay-masked cells:\n{share}\n{t}")
