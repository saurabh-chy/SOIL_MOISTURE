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


def load_ismn_network(root: str | Path, network: str = "OZNET", slots=OZNET_SLOTS, mid_cm=OZNET_MID_CM,
                      min_hours: int = 12, start=None, end=None) -> Cube:
    root = Path(root)
    files = sorted(glob.glob(str(root / network / "*" / f"{network}_*_sm_*.stm")))
    if not files:
        raise FileNotFoundError(f"no soil-moisture .stm files under {root}/{network}")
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
        ts = pd.to_datetime(df.date + " " + df.time, format="%Y/%m/%d %H:%M")
        d = pd.DataFrame({"t": ts[ok], "v": df.v[ok]})
        d["day"] = d.t.dt.floor("D")
        d["hour"] = d.t.dt.floor("h")
        daily = d.groupby("day").agg(v=("v", "mean"), hours=("hour", "nunique"))
        daily = daily[daily.hours >= min_hours].v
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
