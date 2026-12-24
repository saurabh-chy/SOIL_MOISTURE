"""Tables 1-3 for the manuscript (CSV + Markdown) from the result files.

    python scripts/make_tables.py      -> results/tables.md, results/table{1,2,3}.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

NETS = [("caf", "Cook Farm", Path("results")), ("oznet", "OZNET", Path("results/oznet"))]
md = []

# ---------- Table 1: failure census ----------
rows = []
for key, name, folder in NETS:
    c = json.loads((Path("results") / f"{key}_census.json").read_text())
    g = json.loads((folder / f"{key}_gee_failure.json").read_text())
    ni = pd.read_csv(folder / f"{key}_node_influence_summary.csv").set_index("method")
    w = g["wald"]
    rows.append({
        "Network": name,
        "Readings missing": f"{c['missing_share']:.1%}",
        "Median outage (days)": f"{c['median_outage_days']:.0f}",
        "Missing days in outages > 30 d": f"{c['share_missing_days_in_outages_over_30d']:.0%}",
        "P(miss | missed yesterday)": f"{c['p_miss_given_miss']:.3f}",
        "P(miss | recorded yesterday)": f"{c['p_miss_given_ok']:.3f}",
        "All depths together, given any (if independent)": f"{c['all_depths_given_any']:.0%} ({c['all_depths_given_any_if_independent']:.1%})",
        "Days > 90% of network missing": f"{c['days_over_90pct_missing']} of {c['days']}",
        "Missing share by month (min-max)": f"{c['month_min'][1]:.0%}-{c['month_max'][1]:.0%}",
        "Missing share by station (min-max)": f"{c['station_min']:.0%}-{c['station_max']:.0%}",
        "GEE: month (Wald chi2, df, p)": f"{w['month'][0]:.0f}, {w['month'][1]}, {w['month'][2]:.1e}",
        "GEE: year": f"{w['year'][0]:.0f}, {w['year'][1]}, {w['year'][2]:.1e}",
        "GEE: depth": f"{w['depth'][0]:.1f}, {w['depth'][1]}, {w['depth'][2]:.2f}",
        "GEE: sensor type": f"{w['version'][0]:.1f}, {w['version'][1]}, {w['version'][2]:.1e}" if "version" in w else "-",
        "GEE: wetness OR per SD (95% CI)": "{:.2f} ({:.2f}-{:.2f})".format(*g["wetness_OR"]),
        "Top 20% of stations' share of extra error (kriging)": f"{ni.loc['kriging', 'top20_share']:.0%}",
    })
t1 = pd.DataFrame(rows).set_index("Network").T
t1.to_csv("results/table1.csv")
md += ["## Table 1. Sensor failures are not random", "", t1.to_markdown(), ""]

# ---------- Table 2: accuracy and rankings ----------
blocks = []
for key, name, folder in NETS:
    rm = pd.read_csv(folder / "table_rmse.csv").set_index("method")
    gp = pd.read_csv(folder / "table_gap.csv").set_index("method")
    rk = pd.read_csv(folder / "table_rank.csv").set_index("method")
    d = pd.DataFrame({
        f"{name}: random point": rm.random_point.map("{:.4f}".format),
        f"{name}: random block": rm.random_block.map("{:.4f}".format),
        f"{name}: replayed": rm.replay.map("{:.4f}".format),
        f"{name}: gap (95% CI, pairs)": [f"{gp.loc[m, 'gap_vs_point']:+.0%} ({gp.loc[m, 'ci_lo']:+.0%} to {gp.loc[m, 'ci_hi']:+.0%})" for m in rm.index],
        f"{name}: rank point -> replay": [f"{rk.loc[m, 'random_point']} -> {rk.loc[m, 'replay']}" for m in rm.index],
    })
    blocks.append(d)
t2 = pd.concat(blocks, axis=1)
order = pd.read_csv("results/table_rmse.csv").method.tolist()
t2 = t2.loc[order]
t2.to_csv("results/table2.csv")
md += ["## Table 2. Reconstruction RMSE (m3/m3) by mask type, optimism gap and rank", "", t2.to_markdown(), ""]

# ---------- Table 3: decisions and coverage ----------
rows = []
for key, name, folder in NETS:
    R = pd.read_csv(folder / f"{key}_enhance_all.csv")
    R = R.assign(st_rmse=np.sqrt(R.st_sse / R.st_n), wrong=100 * R.wrong / R.st_n,
                 missed=100 * R.missed_dry / R.dry_days.replace(0, np.nan))
    for meth, lab in [("boosted, trained on random", "Boosted trees (random-gap training)"),
                      ("boosted, trained on replay", "Boosted trees (replayed-outage training)"),
                      ("IDW anomaly", "IDW anomaly"), ("climatology", "Climatology")]:
        d = R[R.method == meth].groupby("test_mask")[["st_rmse", "wrong", "missed", "cov95"]].mean()
        p, r = d.loc["random point"], d.loc["replayed real outages"]
        rows.append({"Network": name, "Method": lab,
                     "Storage RMSE, mm (point -> replay)": f"{p.st_rmse:.1f} -> {r.st_rmse:.1f}",
                     "Wrong dry calls, % (point -> replay)": f"{p.wrong:.1f} -> {r.wrong:.1f}",
                     "Dry days missed, % (point -> replay)": f"{p.missed:.1f} -> {r.missed:.1f}",
                     "95% interval coverage (point -> replay)": (f"{p.cov95:.0%} -> {r.cov95:.0%}" if not np.isnan(p.cov95) else "-")})
t3 = pd.DataFrame(rows)
t3.to_csv("results/table3.csv", index=False)
md += ["## Table 3. Decisions based on root-zone storage, and interval coverage", "", t3.to_markdown(index=False), ""]
Path("results/tables.md").write_text("\n".join(md))
print("\n".join(md))
