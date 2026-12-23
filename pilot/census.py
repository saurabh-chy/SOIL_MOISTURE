import pandas as pd, numpy as np
d = pd.read_pickle("daily.pkl"); ver = pd.read_pickle("ver.pkl")
DEPTHS=[30,60,90,120,150]
long = d.melt(id_vars=["Location","Date"], value_vars=[f"VW_{k}cm" for k in DEPTHS], var_name="Depth", value_name="VW")
long["Depth"] = long.Depth.str.extract(r"(\d+)").astype(int)
long["miss"] = long.VW.isna()
# install = first valid reading per sensor; keep only after install
first = long[~long.miss].groupby(["Location","Depth"]).Date.min().rename("install")
last = long[~long.miss].groupby(["Location","Depth"]).Date.max().rename("lastobs")
long = long.join(first, on=["Location","Depth"]).join(last, on=["Location","Depth"])
print("install dates:\n", first.dt.year.value_counts().sort_index())
print("last obs:\n", last.dt.to_period("M").value_counts().sort_index().tail(5))
L = long[long.Date >= long.install].copy()
print("\nrows after install:", len(L), " missing share: %.3f" % L.miss.mean())
L["year"]=L.Date.dt.year; L["month"]=L.Date.dt.month
print("\nmissing share by depth:\n", L.groupby("Depth").miss.mean().round(3))
print("\nby month:\n", L.groupby("month").miss.mean().round(3))
print("\nby year:\n", L.groupby("year").miss.mean().round(3))
bl = L.groupby("Location").miss.mean()
print("\nby location: min %.3f  median %.3f  max %.3f" % (bl.min(), bl.median(), bl.max()))
print(bl.sort_values().tail(6).round(3))
L = L.merge(ver, on=["Location","Depth"], how="left")
print("\nby sensor version:\n", L.groupby("Version").miss.mean().round(3), L.Version.value_counts())
L.to_pickle("long.pkl")
