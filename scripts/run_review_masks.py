"""Extra mask experiments requested in review (fast methods, same seeds as the main study).

--shuffle : spatially shuffled replay. The donor year's outage pattern of each station (all depths,
            exact days) is moved to a randomly chosen other station (3 permutations per pair), so
            outage timing, length and depth co-failure are kept but the geographic arrangement
            of outages across stations is destroyed.
--inst lastvalid : treat sensors as installed only between their first and last valid reading
            (the OZNET definition) instead of from the first valid reading onward (Cook Farm).
Writes results/review/<network>_<tag>_rows_<target>.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask import masks as MK  # noqa: E402
from failmask.experiment import run_target  # noqa: E402

FAST = ["climatology", "persistence", "IDW", "IDW anomaly", "kriging", "boosted trees"]
NET = {"caf": ("data/raw/caf", [2011, 2012, 2013, 2014, 2015]),
       "oznet": ("data/raw/oznet", [2006, 2007, 2008, 2009, 2010])}

ap = argparse.ArgumentParser()
ap.add_argument("--network", choices=list(NET), default="caf")
ap.add_argument("--shuffle", action="store_true")
ap.add_argument("--inst", choices=["first", "lastvalid"], default="first")
a = ap.parse_args()
raw, pool = NET[a.network]
if a.network == "caf":
    from failmask.caf import load_caf
    cube = load_caf(raw)
else:
    from failmask.ismn_net import load_ismn_network
    cube = load_ismn_network(raw)
if a.inst == "lastvalid":
    T = cube.OBS.shape[-1]
    last = np.where(cube.OBS.any(-1), T - 1 - cube.OBS[..., ::-1].argmax(-1), -1)
    cube.INST = cube.INST & (np.arange(T)[None, None, :] <= last[..., None])


def shuffled(cube, target, donor, td, truth, k):
    dd = cube.year_days(donor)[:len(td)]
    dm = MK.donor_outages(cube, dd)
    out = {}
    for s in range(3):
        rng = np.random.default_rng(7000 * target + 10 * donor + s)
        perm = rng.permutation(dm.shape[0])
        while (perm == np.arange(len(perm))).any():          # every station gets another station's pattern
            perm = rng.permutation(dm.shape[0])
        out[f"shuffled_replay_{s}"] = MK.replay(truth, dm[perm])
    return out


tag = ("shuffle" if a.shuffle else "") + ("inst-lastvalid" if a.inst == "lastvalid" else "")
outdir = Path("results/review"); outdir.mkdir(parents=True, exist_ok=True)
for tg in pool[1:]:
    f = outdir / f"{a.network}_{tag}_rows_{tg}.csv"
    if f.exists():
        print("skip", f); continue
    df = run_target(cube, tg, methods=FAST, pool=pool, extra_masks=shuffled if a.shuffle else None)
    df.to_csv(f, index=False)
    print("saved", f, flush=True)
