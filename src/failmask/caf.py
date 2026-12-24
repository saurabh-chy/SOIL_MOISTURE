"""Load the Cook Agronomy Farm (CAF) sensor network into a station x depth x day cube.

Data: Gasch & Brown, CAF sensor network, USDA Ag Data Commons, doi:10.15482/USDA.ADC/1349683.
Download the zip and unpack it; pass the unpacked folder as `raw_dir`.
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEPTHS = [30, 60, 90, 120, 150]


@dataclass
class Cube:
    """Daily volumetric water content and availability masks.

    V     : (n_loc, 5, n_day) water content in m3/m3, NaN where missing
    OBS   : True where a reading exists
    INST  : True on and after each sensor's first valid reading (failures only count here)
    dates : DatetimeIndex of length n_day
    locs  : station names
    XY    : (n_loc, 2) UTM coordinates in metres
    version : (n_loc, 5) sensor model ("TE" or "ECH2O")
    """
    V: np.ndarray
    OBS: np.ndarray
    INST: np.ndarray
    dates: pd.DatetimeIndex
    locs: list
    XY: np.ndarray
    version: np.ndarray
    depths: list = field(default_factory=lambda: list(DEPTHS))        # depth used as a predictor (cm)
    depth_labels: list = field(default_factory=lambda: [str(d) for d in DEPTHS])

    @property
    def year(self):
        return self.dates.year.values

    @property
    def doy(self):
        return np.minimum(self.dates.dayofyear.values, 365)

    def year_days(self, y: int) -> np.ndarray:
        """Indices of days 1-365 of year y (day 366 dropped so years align)."""
        return np.nonzero((self.year == y) & (self.dates.dayofyear.values <= 365))[0]


def _sensor_xy(raw: Path, locs: list) -> np.ndarray:
    import shapefile  # pyshp

    r = shapefile.Reader(str(raw / "CAF_sensors.shp"))
    fields = [f[0] for f in r.fields[1:]]
    xy = {}
    for sr in r.shapeRecords():
        rec = dict(zip(fields, sr.record))
        xy[rec.get("Location", sr.record[0])] = sr.shape.points[0]
    return np.array([xy[l] for l in locs], dtype=float)


def _sensor_version(raw: Path, locs: list) -> np.ndarray:
    txt = (raw / "QC" / "CAF_sensor_version.txt").read_text()
    recs = re.findall(r"(CAF\d{3})\t(\d+)\t(TE|ECH2O)", txt)
    table = {(l, int(d)): v for l, d, v in recs}
    return np.array([[table.get((l, d), "TE") for d in DEPTHS] for l in locs])


def load_caf(raw_dir: str | Path) -> Cube:
    raw = Path(raw_dir)
    files = sorted(glob.glob(str(raw / "caf_sensors" / "Daily" / "*.txt")))
    if not files:
        raise FileNotFoundError(f"No daily files under {raw}/caf_sensors/Daily - is raw_dir the unpacked CAF zip?")
    d = pd.concat([pd.read_csv(f, sep="\t", na_values=["NA"]) for f in files], ignore_index=True)
    d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")
    locs = sorted(d.Location.unique())
    dates = pd.date_range(d.Date.min(), d.Date.max())
    li = {l: i for i, l in enumerate(locs)}
    V = np.full((len(locs), len(DEPTHS), len(dates)), np.nan)
    t = (d.Date - dates[0]).dt.days.values
    l = d.Location.map(li).values
    for j, dep in enumerate(DEPTHS):
        V[l, j, t] = d[f"VW_{dep}cm"].values
    OBS = ~np.isnan(V)
    # installed = on/after first valid reading of that sensor
    first = np.where(OBS.any(-1), OBS.argmax(-1), V.shape[-1])
    INST = np.arange(V.shape[-1])[None, None, :] >= first[..., None]
    return Cube(V, OBS, INST, dates, locs, _sensor_xy(raw, locs), _sensor_version(raw, locs))
