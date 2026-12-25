"""Load an ISMN network download (Header+values .stm files) into a daily Cube.

Depth slots are defined by the caller as (label, (from_m, to_m) ranges) so that sensors at
nominally equal depths (e.g. OZNET 0-0.05 m Hydraprobe and 0-0.08 m CS615) share one slot.

A day counts as recorded when at least `min_hours` distinct hours carry a valid reading.
Valid = ISMN flag starting with G or D. C flags (physically impossible values) are treated as
failures; D flags (dubious) are kept because their rules fire on many genuine readings.
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .caf import Cube

OZNET_SLOTS = [
    ("surface", [(0.0, 0.05), (0.0, 0.08)]),
    ("0-30", [(0.0, 0.30)]),
    ("30-60", [(0.30, 0.60)]),
    ("60-90", [(0.60, 0.90), (0.57, 0.87)]),
]
OZNET_MID_CM = [4, 15, 45, 75]


def _read_stm(path: str):
    with open(path) as f:
        head = f.readline().split()
    lat, lon = float(head[3]), float(head[4])
    d0, d1 = float(head[6]), float(head[7])
    sensor = re.findall(r"'(.*)'", " ".join(head))
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, usecols=[0, 1, 2, 3],
                     names=["date", "time", "v", "flag"], dtype={"v": float, "flag": str})
    return dict(lat=lat, lon=lon, d0=d0, d1=d1, sensor=sensor[0] if sensor else "", df=df)


def auto_slots(files, min_share: float = 0.25, max_slots: int = 6):
    """Depth slots for any ISMN network: every (from, to) depth range used at >= min_share of stations."""
    seen = {}
    for f in files:
        with open(f) as fh:
            h = fh.readline().split()
        seen.setdefault((float(h[6]), float(h[7])), set()).add(Path(f).parent.name)
    n_st = len({Path(f).parent.name for f in files})
    # merge ranges that start at the same depth and whose midpoints are within 3 cm (e.g. 0-5 and 0-8 cm probes)
    groups = []
    for k in sorted(seen, key=lambda k: (k[0], k[1])):
        g = next((g for g in groups if abs(g["top"] - k[0]) < 1e-6 and abs(g["mid"] - (k[0] + k[1]) / 2) <= 0.03), None)
        if g is None:
            groups.append(dict(top=k[0], mid=(k[0] + k[1]) / 2, ranges=[k], st=set(seen[k])))
        else:
            g["ranges"].append(k)
            g["st"] |= seen[k]
    keep = [g for g in groups if len(g["st"]) >= min_share * n_st]
    keep = sorted(keep, key=lambda g: -len(g["st"]))[:max_slots]
    keep = sorted(keep, key=lambda g: g["mid"])
    slots = [(f"{g['ranges'][0][0] * 100:g}-{max(b for _, b in g['ranges']) * 100:g}", g["ranges"]) for g in keep]
    mid = [100 * g["mid"] for g in keep]
    return slots, mid


def load_ismn_network(root: str | Path, network: str = "OZNET", slots=OZNET_SLOTS, mid_cm=OZNET_MID_CM,
                      min_hours: int = 12, start=None, end=None, plausible: bool = False) -> Cube:
    """slots="auto" picks depth slots from the network's own depth ranges (for any ISMN network)."""
    root = Path(root)
    files = sorted(glob.glob(str(root / network / "*" / "*_sm_*.stm")))
    if not files:
        raise FileNotFoundError(f"no soil-moisture .stm files under {root}/{network}")
    if isinstance(slots, str) and slots == "auto":
        slots, mid_cm = auto_slots(files)
    recs = []
    for f in files:
        station = Path(f).parent.name
        r = _read_stm(f)
        slot = None
        for k, (_, ranges) in enumerate(slots):
            if any(abs(r["d0"] - a) < 1e-6 and abs(r["d1"] - b) < 1e-6 for a, b in ranges):
                slot = k
        if slot is None:
            continue
        df = r["df"]
        ok = df.flag.str[0].isin(["G", "D"]) & df.v.notna()
        if plausible:                                   # optional: drop values outside the ISMN C-flag limits
            ok &= (df.v >= 0) & (df.v <= 0.6)
        ts = pd.to_datetime(df.date + " " + df.time, format="%Y/%m/%d %H:%M")
        d = pd.DataFrame({"t": ts[ok], "v": df.v[ok]})
        d["day"] = d.t.dt.floor("D")
        d["hour"] = d.t.dt.floor("h")
        daily = d.groupby("day").agg(v=("v", "mean"), hours=("hour", "nunique"))
        # sub-daily sensors need min_hours distinct hours; daily or sparse sensors (e.g. GPS reflectometry)
        # need half their usual number of readings per day (hourly records keep the min_hours rule unchanged)
        thr = min(min_hours, max(1, int(np.ceil(0.5 * daily.hours.median())))) if len(daily) else min_hours
        daily = daily[daily.hours >= thr].v
        recs.append(dict(station=station, slot=slot, lat=r["lat"], lon=r["lon"], sensor=r["sensor"], daily=daily))
    stations = sorted({r["station"] for r in recs})
    all_days = pd.concat([r["daily"] for r in recs]).index
    dates = pd.date_range(start or all_days.min(), end or all_days.max())
    si = {s: i for i, s in enumerate(stations)}
    V = np.full((len(stations), len(slots), len(dates)), np.nan)
    version = np.full((len(stations), len(slots)), "", dtype=object)
    latlon = np.zeros((len(stations), 2))
    for r in recs:
        i, j = si[r["station"]], r["slot"]
        s = r["daily"].reindex(dates)
        # if two sensors share a slot (sensor replacement), keep the first non-missing value
        V[i, j] = np.where(np.isnan(V[i, j]), s.values, V[i, j])
        version[i, j] = r["sensor"] if not version[i, j] else version[i, j] + "+" + r["sensor"]
        latlon[i] = (r["lat"], r["lon"])
    # metres on a local equirectangular projection
    lat0 = np.deg2rad(latlon[:, 0].mean())
    XY = np.column_stack([np.deg2rad(latlon[:, 1]) * 6371000 * np.cos(lat0), np.deg2rad(latlon[:, 0]) * 6371000])
    OBS = ~np.isnan(V)
    first = np.where(OBS.any(-1), OBS.argmax(-1), V.shape[-1])
    last = np.where(OBS.any(-1), V.shape[-1] - 1 - OBS[..., ::-1].argmax(-1), -1)
    t = np.arange(V.shape[-1])[None, None, :]
    INST = (t >= first[..., None]) & (t <= last[..., None])   # installed = between first and last valid reading
    return Cube(V, OBS, INST, dates, stations, XY, version.astype(str), depths=list(mid_cm),
                depth_labels=[s[0] for s in slots])
