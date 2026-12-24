"""Extended experiment: adds model-based realistic masks and records errors per station.

Per-station errors feed the station-block bootstrap and the node-influence analysis.
Uses the fast methods (climatology, persistence, IDW anomaly, kriging, boosted trees).

    python scripts/run_extended.py --network caf
    python scripts/run_extended.py --network oznet --raw data/raw/oznet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask.experiment import run_target  # noqa: E402
from failmask.failmodel import FailureModel  # noqa: E402

NET = {"caf": dict(raw="data/raw/caf", targets=[2012, 2013, 2014, 2015], pool=[2011, 2012, 2013, 2014, 2015]),
       "oznet": dict(raw="data/raw/oznet", targets=[2007, 2008, 2009, 2010], pool=[2006, 2007, 2008, 2009, 2010])}
FAST = ["climatology", "persistence", "IDW anomaly", "kriging", "boosted trees"]

ap = argparse.ArgumentParser()
ap.add_argument("--network", choices=list(NET), default="caf")
ap.add_argument("--raw", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = NET[a.network]
if a.network == "caf":
    from failmask.caf import load_caf
    cube = load_caf(a.raw or cfg["raw"])
else:
    from failmask.ismn_net import load_ismn_network
    cube = load_ismn_network(a.raw or cfg["raw"])
out = Path(a.out or ("results" if a.network == "caf" else "results/oznet"))
out.mkdir(parents=True, exist_ok=True)

models = {}


def modelled(cube, target, donor, td, truth, k, seeds=(0, 1, 2)):
    if target not in models:
        models[target] = FailureModel().fit(cube, [y for y in cfg["pool"] if y != target])
    fm = models[target]
    res = {}
    for s in seeds:
        rng = np.random.default_rng(5000 * target + 10 * donor + s)
        res[f"modelled_{s}"] = fm.matched(cube, td, truth, k, rng)
    return res


frames = [run_target(cube, tg, methods=FAST, pool=cfg["pool"], by_station=True, extra_masks=modelled)
          for tg in cfg["targets"]]
R = pd.concat(frames, ignore_index=True)
R.to_csv(out / f"{a.network}_station_rows.csv.gz", index=False)
print("saved", out / f"{a.network}_station_rows.csv.gz", len(R))
