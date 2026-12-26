"""Schematic of the four mask types on real Cook Farm data (Figure 1).

Rows are the 42 stations at 30 cm; columns are days of target year 2013. Grey = recorded and visible,
white = not recorded (a real outage in the target year), colour = recorded but hidden for testing.
Every panel hides the same number of recorded cells (matched to the replayed outages of donor year 2012).
    python scripts/make_fig_masks.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask import masks as MK  # noqa: E402
from failmask.caf import load_caf  # noqa: E402
from failmask.failmodel import FailureModel  # noqa: E402

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.titlesize": 9.5, "axes.titleweight": "bold"})
cube = load_caf("data/raw/caf")
tg, dn = 2013, 2012
td, dd = cube.year_days(tg), cube.year_days(dn)
n = min(len(td), len(dd)); td, dd = td[:n], dd[:n]
truth = cube.OBS[:, :, td]
dm = MK.donor_outages(cube, dd)
rep = MK.replay(truth, dm)
k = int(rep.sum())
rng = np.random.default_rng(1)
masks = {"a  Random point": MK.random_point(truth, k, rng),
         "b  Random block (real outage lengths)": MK.random_block(truth, k, MK.run_lengths(dm), rng)}
fm = FailureModel().fit(cube, [2011, 2012, 2014, 2015])
masks["c  Replayed outages (donor year 2012)"] = rep
masks["d  Modelled outages (fitted simulator)"] = fm.matched(cube, td, truth, k, np.random.default_rng(2))
# all 42 stations at 30 cm
d0 = 0
sel = np.arange(truth.shape[0])
cmap = ListedColormap(["white", "#d9d9d9", "#1f4fa8"])
fig, axes = plt.subplots(4, 1, figsize=(7.2, 6.4), sharex=True)
for ax, (title, m) in zip(axes, masks.items()):
    img = np.where(~truth[sel, d0], 0, np.where(m[sel, d0], 2, 1))
    ax.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax.set_yticks([0, len(sel) - 1], ["station 1", f"station {len(sel)}"], fontsize=7.5)
    ax.set_title(title, loc="left")
axes[-1].set_xticks([0, 59, 120, 181, 243, 304], ["Jan", "Mar", "May", "Jul", "Sep", "Nov"])
handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#999") for c in ["#d9d9d9", "#1f4fa8", "white"]]
fig.legend(handles, ["recorded, visible to the method", "recorded, hidden and scored", "not recorded (real outage)"],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Four test masks hiding the same number of readings (Cook Farm 2013; 30 cm shown)", x=0.02, ha="left",
             fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("figures/fig1_mask_types.png", dpi=300, bbox_inches="tight")
fig.savefig("figures/fig1_mask_types.pdf", bbox_inches="tight")
print("saved")
