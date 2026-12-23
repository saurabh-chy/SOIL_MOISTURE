import pandas as pd, numpy as np, glob, os, shapefile
import os
RAW = os.environ.get("CAF_RAW", "../data/raw/caf")
DEPTHS = [30, 60, 90, 120, 150]

def load_daily():
    frames = [pd.read_csv(f, sep="\t", na_values=["NA"]) for f in sorted(glob.glob(f"{RAW}/caf_sensors/Daily/*.txt"))]
    d = pd.concat(frames, ignore_index=True)
    d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")
    return d

def sensor_xy():
    r = shapefile.Reader(f"{RAW}/CAF_sensors.shp")
    flds = [f[0] for f in r.fields[1:]]
    rows = []
    for sr in r.shapeRecords():
        rec = dict(zip(flds, sr.record)); x, y = sr.shape.points[0]
        rows.append({"Location": rec.get("Location", rec.get(flds[0])), "x": x, "y": y, **{k: v for k, v in rec.items()}})
    return pd.DataFrame(rows)

def sensor_version():
    txt = open(f"{RAW}/QC/CAF_sensor_version.txt").read()
    recs = __import__("re").findall(r"(CAF\d{3})\t(\d+)\t(TE|ECH2O)", txt)
    return pd.DataFrame(recs, columns=["Location", "Depth", "Version"]).astype({"Depth": int})

if __name__ == "__main__":
    d = load_daily()
    print(d.shape, d.Location.nunique(), d.Date.min(), d.Date.max())
    xy = sensor_xy(); print(xy.head(3)); print(xy.columns.tolist())
    v = sensor_version(); print(v.Version.value_counts())
    d.to_pickle("daily.pkl"); xy.to_pickle("xy.pkl"); v.to_pickle("ver.pkl")
