"""Training on realistic gaps, interval coverage and storage decisions, for either network.

    python scripts/run_enhancements.py --network caf
    python scripts/run_enhancements.py --network oznet --raw data/raw/oznet
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask.enhance import run_enhancements, summarise  # noqa: E402

NET = {
    "caf": dict(raw="data/raw/caf", targets=[2012, 2013, 2014, 2015], pool=[2011, 2012, 2013, 2014, 2015],
                slots=[0, 1, 2, 3, 4], layer_mm=[450, 300, 300, 300, 300]),   # layers 0-45, 45-75, ..., 135-165 cm
    "oznet": dict(raw="data/raw/oznet", targets=[2007, 2008, 2009, 2010], pool=[2006, 2007, 2008, 2009, 2010],
                  slots=[1, 2, 3], layer_mm=[300, 300, 300]),  # 0-30, 30-60, 60-90 cm (surface probe excluded)
}
ap = argparse.ArgumentParser()
ap.add_argument("--network", choices=list(NET), default="caf")
ap.add_argument("--raw", default=None)
ap.add_argument("--targets", nargs="+", type=int, default=None)
ap.add_argument("--out", default="results")
a = ap.parse_args()
cfg = NET[a.network]
if a.network == "caf":
    from failmask.caf import load_caf
    cube = load_caf(a.raw or cfg["raw"])
else:
    from failmask.ismn_net import load_ismn_network
    cube = load_ismn_network(a.raw or cfg["raw"])
R = run_enhancements(cube, a.targets or cfg["targets"], cfg["pool"], cfg["slots"], layer_mm=cfg["layer_mm"])
Path(a.out).mkdir(parents=True, exist_ok=True)
tag = "_".join(map(str, a.targets)) if a.targets else "all"
R.to_csv(Path(a.out) / f"{a.network}_enhance_{tag}.csv", index=False)
if not a.targets:
    s = summarise(R)
    pd.set_option("display.width", 200)
    for k, v in s.items():
        print(f"\n== {k}\n", v.round(4) if hasattr(v, "round") else v)
