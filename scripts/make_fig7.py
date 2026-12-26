"""Figure 7: optimism gap across 18 networks, and what predicts it.

    python scripts/make_fig7.py      (after scripts/summarize_multinetwork.py)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})
S = pd.read_csv("results/multi/summary_networks.csv")
S = S.sort_values("gap_IDW anomaly")
COL = {"climatology": "#9e9e9e", "IDW anomaly": "#7aa2e8", "kriging": "#1f4fa8", "boosted trees": "#e08a2c",
       "persistence": "#a8471f"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 6.4), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.45))
y = np.arange(len(S))
MK = {"climatology": "o", "IDW anomaly": "s", "kriging": "D", "boosted trees": "^", "persistence": "v"}
for m, off in [("climatology", -0.3), ("IDW anomaly", -0.15), ("kriging", 0.0), ("boosted trees", 0.15),
               ("persistence", 0.3)]:
    v = S[f"gap_{m}"].values * 100
    a1.scatter(v, y + off, s=24, marker=MK[m], color=COL[m], label=m.capitalize() if m != "IDW anomaly" else m,
               zorder=3, edgecolor="white", linewidth=0.4)
a1.set_xscale("symlog", linthresh=10)
a1.set_xticks([-10, 0, 10, 30, 100, 300])
a1.set_xticklabels(["-10", "0", "10", "30", "100", "300"])
a1.set_xlim(-12, 800)
a1.axvline(0, color="#555", lw=0.8)
a1.set_yticks(y)
a1.set_yticklabels(S.network, fontsize=9.5)
for lab in a1.get_yticklabels():
    if lab.get_text() in ("Cook Farm", "OZNET"):
        lab.set_fontweight("bold")
a1.set_xlabel("Optimism gap (%)")
a1.set_title("a  Gap by network (18 networks)", loc="left")
a1.grid(axis="x", color="#eee", zorder=0)
a1.legend(loc="upper center", bbox_to_anchor=(0.75, 1.13), ncol=5, fontsize=7.5, handletextpad=0.1, columnspacing=0.8)
x = S.share_long.values * 100
for m in ["persistence", "boosted trees"]:
    v = S[f"gap_{m}"].values * 100
    r = stats.spearmanr(x, v)
    a2.scatter(x, v, s=28, marker=MK[m], color=COL[m], edgecolor="white", linewidth=0.4, zorder=3,
               label=f"{m.capitalize()} (\u03c1 = {r.statistic:.2f})")
a2.set_xlabel("Missing days in outages > 30 d (%)")
a2.set_ylabel("Optimism gap (%)")
a2.set_title("b  Gap vs outage length", loc="left")
a2.legend(loc="upper left", fontsize=7.5)
a2.grid(color="#eee", zorder=0)
fig.suptitle("Random gaps flatter reconstruction methods in almost every network", x=0.02, ha="left", fontweight="bold", y=1.06)
fig.savefig("figures/fig7_multinetwork.png", dpi=300, bbox_inches="tight")
fig.savefig("figures/fig7_multinetwork.pdf", bbox_inches="tight")
print("saved")
