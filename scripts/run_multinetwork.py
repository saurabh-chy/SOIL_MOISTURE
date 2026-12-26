"""Multi-network study: failure census and optimism gap for any ISMN network, with one command per network.

For each network:
  1. load all soil-moisture files with automatic depth slots (sensor depths used at >= 25% of stations);
     a day counts as recorded when >= 12 distinct hours carry a G- or D-flagged reading;
  2. pick the five consecutive years with the most recorded sensor-days (at least 5 stations recording
     in every year); the last four are targets, each paired with the other four years as donors (16 pairs);
     networks with shorter records use the longest window available (at least two years, all pairs);
  3. failure census over those five years (same statistics as for Cook Farm and OZNET);
  4. fast methods (climatology, persistence, IDW anomaly, boosted trees; residual kriging when <= 60
     stations) under random point, random block and replayed masks of equal size, one random seed.

    python scripts/run_multinetwork.py HOBE --root /path/to/ismn_download
Writes results/multi/<NET>_census.json and results/multi/<NET>_rows.csv.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask.experiment import run_target  # noqa: E402
from failmask.ismn_net import load_ismn_network  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("network")
ap.add_argument("--root", default="data/raw/ismn", help="unzipped ISMN download (folder with one sub-folder per network)")
ap.add_argument("--out", default="results/multi")
ap.add_argument("--min_stations", type=int, default=5)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cache = Path(a.root) / f"{a.network}_cube.pkl"
t0 = time.time()
if cache.exists():
    cube = pickle.load(open(cache, "rb"))
else:
    cube = load_ismn_network(a.root, network=a.network, slots="auto")
    pickle.dump(cube, open(cache, "wb"))
# physically impossible values (outside 0-0.6 m3/m3, the ISMN C-flag limits) count as failures
bad = cube.OBS & ((cube.V < 0) | (cube.V > 0.6))
if bad.any():
    cube.V[bad] = np.nan
    cube.OBS[bad] = False
print(f"{a.network}: {len(cube.locs)} stations, slots {cube.depth_labels}, "
      f"{cube.dates[0].date()}..{cube.dates[-1].date()} ({time.time() - t0:.0f}s)", flush=True)

# ---- choose the five-year window
years = sorted(set(cube.year.tolist()))
rec_y = {y: cube.OBS[:, :, cube.year_days(y)].sum() for y in years}
st_y = {y: int((cube.OBS[:, :, cube.year_days(y)].mean((1, 2)) > 0.3).sum()) for y in years}
best = None
for L in (5, 4, 3, 2):                              # prefer five years; shorter records use what exists
    for y0 in years:
        win = list(range(y0, y0 + L))
        if not all(y in rec_y for y in win) or min(st_y[y] for y in win) < a.min_stations:
            continue
        score = sum(rec_y[y] for y in win)
        if best is None or score > best[0]:
            best = (score, win)
    if best is not None:
        break
if best is None:
    json.dump({"network": a.network, "skipped": "no five-year window with enough stations"},
              open(out / f"{a.network}_census.json", "w"), indent=1)
    sys.exit(f"{a.network}: skipped, no five-year window with >= {a.min_stations} stations")
pool = best[1]
targets = pool[1:] if len(pool) == 5 else pool   # 16 pairs for five years; all pairs otherwise
print(f"window {pool}, stations recording per year {[st_y[y] for y in pool]}", flush=True)


# ---- failure census over the window
def runs(m):
    r, c = [], 0
    for v in m:
        if v:
            c += 1
        elif c:
            r.append(c)
            c = 0
    if c:
        r.append(c)
    return r


days = np.concatenate([cube.year_days(y) for y in pool])
INST, OBS = cube.INST[:, :, days], cube.OBS[:, :, days]
miss = INST & ~OBS
n_loc, n_dep, T = miss.shape
rl = []
for i in range(n_loc):
    for j in range(n_dep):
        rl += runs(miss[i, j][INST[i, j]])
rl = np.array(rl) if rl else np.array([0])
prev, cur = miss[..., :-1], miss[..., 1:]
both = INST[..., :-1] & INST[..., 1:]
p_mm = (prev & cur & both).sum() / max((prev & both).sum(), 1)
p_mo = (~prev & cur & both).sum() / max((~prev & both).sum(), 1)
st_any = INST.any(1)
anyfail = (miss.any(1) & st_any)
allfail = ((miss | ~INST).all(1) & st_any & (INST.sum(1) >= 2))
multi = INST.sum(1) >= 2
pr = np.array([miss[:, j][INST[:, j]].mean() if INST[:, j].any() else 0 for j in range(n_dep)])
net_day = miss.sum((0, 1)) / np.maximum(INST.sum((0, 1)), 1)
month = cube.dates.month.values[days]
by_month = pd.Series(miss.sum((0, 1))).groupby(month).sum() / pd.Series(INST.sum((0, 1))).groupby(month).sum()
by_station = miss.sum((1, 2)) / np.maximum(INST.sum((1, 2)), 1)
inst_st = INST.sum((1, 2)) > 0
lat = np.nan
census = dict(
    network=a.network, stations=int(inst_st.sum()), slots=cube.depth_labels, window=pool,
    missing_share=float(miss.sum() / INST.sum()), outages=int(len(rl)), median_outage_days=float(np.median(rl)),
    p90_outage_days=float(np.percentile(rl, 90)),
    share_missing_days_in_outages_over_30d=float(rl[rl > 30].sum() / max(rl.sum(), 1)),
    p_miss_given_miss=float(p_mm), p_miss_given_ok=float(p_mo),
    all_depths_given_any=float((allfail & multi).sum() / max((anyfail & multi).sum(), 1)),
    all_depths_given_any_if_independent=float(np.prod(pr[pr > 0]) / (1 - np.prod(1 - pr[pr > 0]))) if n_dep > 1 else np.nan,
    days_over_90pct_missing=int((net_day > 0.9).sum()), days=int(T),
    month_min=float(by_month.min()), month_max=float(by_month.max()),
    station_min=float(by_station[inst_st].min()), station_max=float(by_station[inst_st].max()),
    median_neighbour_km=float(np.median(np.sort(np.linalg.norm(cube.XY[:, None] - cube.XY[None], axis=2), 1)[:, 1]) / 1000),
)
json.dump(census, open(out / f"{a.network}_census.json", "w"), indent=1)
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in census.items()}), flush=True)

# ---- methods under matched masks
methods = ["climatology", "persistence", "IDW anomaly", "boosted trees"] + (["kriging"] if n_loc <= 60 else [])
frames = []
for tg in targets:
    frames.append(run_target(cube, tg, methods=methods, pool=pool, seeds=(0,), log=lambda s: None))
    print(f"  target {tg} done ({time.time() - t0:.0f}s)", flush=True)
R = pd.concat(frames, ignore_index=True)
R.insert(0, "network", a.network)
R.to_csv(out / f"{a.network}_rows.csv", index=False)
g = R.groupby(["method", "mask"])[["sse", "n"]].sum()
rm = np.sqrt(g.sse / g.n).unstack("mask")
rm["gap"] = rm["replay"] / rm["random_point"] - 1
print(rm.round(4), flush=True)
