"""Figures 1-6 for the manuscript (PNG 300 dpi + PDF) from the result files.

    python scripts/make_figures.py
Needs data/raw/caf and data/raw/oznet for Figure 1 and the results/ files for the rest.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask.caf import load_caf  # noqa: E402
from failmask.ismn_net import load_ismn_network  # noqa: E402

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})
ACC = "#2a6fdb"          # accent
GREY = "#8c8c8c"
MASK_COL = {"random_point": "#c6d7f5", "random_block": "#7aa2e8", "replay": "#1f4fa8", "modelled": "#e08a2c"}
MASK_LAB = {"random_point": "Random point", "random_block": "Random block (real lengths)",
            "replay": "Replayed real outages", "modelled": "Modelled outages"}
NETS = [("caf", "Cook Agronomy Farm", Path("results")), ("oznet", "OZNET", Path("results/oznet"))]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def rows(folder):
    files = sorted(f for f in folder.glob("rows_*.csv") if f.stem.split("_")[1].isdigit())
    R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    g = R.groupby(["target", "donor", "mask", "method"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
    g["rmse"] = np.sqrt(g.sse / g.n)
    return g


# ---------------- Figure 1: availability ----------------
def fig1():
    caf = load_caf("data/raw/caf")
    oz = load_ismn_network("data/raw/oznet")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw=dict(width_ratios=[4, 1.1], hspace=0.5, wspace=0.12))
    for r, (cube, name, y0, y1) in enumerate([(caf, "Cook Agronomy Farm", 2007, 2016), (oz, "OZNET", 2006, 2010)]):
        keep = (cube.year >= y0) & (cube.year <= y1)
        inst = cube.INST[:, :, keep]
        obs = cube.OBS[:, :, keep]
        share_missing = np.where(inst.any(1), (inst & ~obs).sum(1) / np.maximum(inst.sum(1), 1), np.nan)
        order = np.argsort(np.nanmean(share_missing, 1))
        ax = axes[r, 0]
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("m", ["#f2f2f2", "#9ab8ee", "#1f4fa8"])
        cmap.set_bad("white")
        d = cube.dates[keep]
        ax.imshow(share_missing[order], aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                  extent=[matplotlib.dates.date2num(d[0]), matplotlib.dates.date2num(d[-1]), len(order), 0])
        ax.xaxis_date()
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        ax.set_ylabel("Station (sorted)")
        ax.set_yticks([])
        ax.set_title(f"{name} ({y0}\u2013{y1})", loc="left")
        miss = inst & ~obs
        months = cube.dates.month.values[keep]
        bm = [miss[:, :, months == k].sum() / max(inst[:, :, months == k].sum(), 1) for k in range(1, 13)]
        ax2 = axes[r, 1]
        ax2.barh(range(12), bm, color=[ACC if v == max(bm) else GREY for v in bm], height=0.7)
        ax2.set_yticks(range(12), list("JFMAMJJASOND"))
        ax2.invert_yaxis()
        ax2.set_xlabel("Missing share")
        ax2.set_title("By month", loc="left", fontsize=9)
        for k, v in enumerate(bm):
            if v == max(bm):
                ax2.text(v + 0.01, k, f"{v:.0%}", va="center", fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes[:, 0], orientation="horizontal", fraction=0.04, pad=0.1, aspect=40)
    cb.set_label("Share of installed depths missing per station-day (white = not installed)")
    fig.suptitle("Sensor failures are long, seasonal and station-specific", x=0.02, ha="left", fontweight="bold", y=0.99)
    save(fig, "fig1_availability")


# ---------------- Figure 2: RMSE by method and mask ----------------
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    for ax, (key, name, folder) in zip(axes, NETS):
        g = rows(folder)
        tab = g.groupby(["method", "mask"]).rmse.mean().unstack()
        tab = tab.sort_values("replay", ascending=False)
        y = np.arange(len(tab))
        for i, (m, r) in enumerate(tab.iterrows()):
            ax.plot([r.min(), r.max()], [i, i], color="#d0d0d0", lw=1.2, zorder=1)
        for msk, mk in [("random_point", "o"), ("random_block", "s"), ("replay", "D")]:
            filled = msk != "random_point"
            ax.scatter(tab[msk], y, s=36, marker=mk, color=MASK_COL[msk] if filled else "white",
                       edgecolor=MASK_COL[msk] if filled else "#1f4fa8", lw=1.0 if not filled else 0.6, zorder=3,
                       label=MASK_LAB[msk])
        ax.set_yticks(y, tab.index)
        ax.set_xlabel("RMSE (m$^3$ m$^{-3}$)")
        ax.set_title(name, loc="left")
        ax.grid(axis="x", color="#eeeeee")
        ax.set_xlim(0, None)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.2), ncol=3)
    fig.suptitle("Random-gap tests flatter the methods that rely on a sensor's own recent readings", x=0.02, ha="left",
                 fontweight="bold")
    save(fig, "fig2_rmse_by_mask")


# ---------------- Figure 3: rank change ----------------
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    X = [0, 1.6, 3.2]
    for ax, (key, name, folder) in zip(axes, NETS):
        g = rows(folder)
        tab = g.groupby(["method", "mask"]).rmse.mean().unstack()[["random_point", "random_block", "replay"]]
        rk = tab.rank()
        n = len(rk)
        for m, r in rk.iterrows():
            moved = abs(r.random_point - r.replay) >= 2
            c = ACC if moved else GREY
            ax.plot(X, r.values, color=c, lw=2 if moved else 1, marker="o", ms=4)
            ax.text(X[0] - 0.12, r.random_point, f"{int(r.random_point)}  {m}", ha="right", va="center", fontsize=7.5,
                    color=c if moved else "#444")
            ax.text(X[2] + 0.12, r.replay, f"{m}  {int(r.replay)}", ha="left", va="center", fontsize=7.5,
                    color=c if moved else "#444")
        ax.set_xticks(X, ["Random\npoint", "Random\nblock", "Replayed\noutages"], fontsize=8)
        ax.set_yticks([])
        ax.set_ylim(n + 0.6, 0.4)
        ax.set_xlim(-2.0, 5.2)
        ax.set_title(name, loc="left")
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", length=0)
    fig.suptitle("Method rankings change once gaps look like real outages (1 = lowest RMSE; blue = moved 2+ places)",
                 x=0.02, ha="left", fontweight="bold", fontsize=9.5)
    save(fig, "fig3_rank_change")


# ---------------- Figure 4: decisions ----------------
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    meths = [("boosted, trained on random", "Boosted\ntrees"), ("IDW anomaly", "IDW\nanomaly"), ("climatology", "Climatology")]
    for ax, (key, name, folder) in zip(axes, NETS):
        R = pd.read_csv(folder / f"{key}_enhance_all.csv")
        R["missed_pct"] = 100 * R.missed_dry / R.dry_days.replace(0, np.nan)
        t = R.pivot_table(index="method", columns="test_mask", values="missed_pct")
        x = np.arange(len(meths))
        w = 0.36
        a1 = [t.loc[m, "random point"] for m, _ in meths]
        a2 = [t.loc[m, "replayed real outages"] for m, _ in meths]
        ax.bar(x - w / 2, a1, w, color=MASK_COL["random_point"], label="Random point gaps")
        ax.bar(x + w / 2, a2, w, color=MASK_COL["replay"], label="Replayed real outages")
        for xi, v1, v2 in zip(x, a1, a2):
            ax.text(xi - w / 2, v1 + 1, f"{v1:.0f}", ha="center", fontsize=7.5)
            ax.text(xi + w / 2, v2 + 1, f"{v2:.0f}", ha="center", fontsize=7.5)
        ax.set_xticks(x, [l for _, l in meths])
        ax.set_title(name, loc="left")
    axes[0].set_ylabel("Truly dry station-days missed (%)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Under real outages, reconstructed storage misses far more dry days", x=0.02, ha="left", fontweight="bold",
                 y=1.03)
    save(fig, "fig4_dry_days_missed")


# ---------------- Figure 5: coverage ----------------
def fig5():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    labs, ys = [], []
    yy = 0
    for key, name, folder in NETS:
        R = pd.read_csv(folder / f"{key}_enhance_all.csv")
        b = R[R.method.str.startswith("boosted")]
        for s, sl in [("random", "random gaps"), ("block", "random blocks"), ("replay", "replayed outages")]:
            for tm, tl in ([("random point", "random gaps")] if s == "random" else []) + [("replayed real outages", "real outages")]:
                d = b[(b.method == f"boosted, trained on {s}") & (b.test_mask == tm)].cov95 * 100
                col = ACC if (s == "random" and tm != "random point") else GREY
                ax.plot([d.min(), d.max()], [yy, yy], color=col, lw=2)
                ax.scatter([d.mean()], [yy], color=col, s=40, zorder=3, edgecolor="white")
                ax.text(d.max() + 1.2, yy, f"{d.mean():.0f}%", va="center", fontsize=8, fontweight="bold" if col == ACC else None)
                labs.append(f"{name.replace('Cook Agronomy Farm', 'Cook Farm')}: {sl} \u2192 {tl}")
                ys.append(yy)
                yy += 1
        yy += 0.6
    ax.axvline(95, color="#555", ls="--", lw=1)
    ax.text(94, ys[-1] + 0.9, "95% target", ha="right", va="center", fontsize=8, color="#555")
    ax.set_yticks(ys, labs, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Coverage of nominal 95% intervals (%)  [labels: calibration gaps \u2192 test gaps; dot = mean, line = range]",
                  fontsize=8.5)
    ax.set_ylim(ys[-1] + 1.4, -0.7)
    fig.suptitle("Intervals tuned on random gaps are far too narrow for real outages", x=0.02, ha="left", fontweight="bold")
    save(fig, "fig5_coverage")


# ---------------- Figure 6: node influence ----------------
def fig6():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for ax, (key, name, folder), loader in zip(axes, NETS, [lambda: load_caf("data/raw/caf"), lambda: load_ismn_network("data/raw/oznet")]):
        f = folder / f"{key}_node_influence.csv"
        if not f.exists():
            ax.set_visible(False)
            continue
        cube = loader()
        g = pd.read_csv(f)
        g = g[g.method == "kriging"].set_index("station")
        xy = pd.DataFrame(cube.XY, index=cube.locs, columns=["x", "y"]).loc[g.index]
        km = (xy - xy.min()) / 1000.0
        inf = g.influence.clip(lower=0) * 100
        top = inf.rank(ascending=False) <= max(1, round(0.2 * len(inf)))
        size = lambda v: 12 + 60 * v / max(inf.max(), 1e-9)
        ax.scatter(km.x, km.y, s=size(inf), color=np.where(top, ACC, GREY), alpha=0.85, edgecolor="white", lw=0.5)
        ref = [round(inf.max() / 4, 1), round(inf.max() / 2, 1), round(inf.max(), 1)]
        hs = [ax.scatter([], [], s=size(v), color=GREY, alpha=0.85, edgecolor="white") for v in ref]
        ax.legend(hs, [f"+{v:.1f}%" for v in ref], title="Extra error", fontsize=7, title_fontsize=7,
                  loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, borderpad=0.5, labelspacing=0.9)
        ax.set_aspect("equal")
        ax.set_xlabel("km east")
        ax.set_ylabel("km north")
        share = inf[top].sum() / inf.sum()
        ax.set_title(name, loc="left", fontsize=9.5, pad=30)
        ax.text(0.0, 1.02, f"Top 20% (blue) = {share:.0%} of extra error\nLargest single-station loss: +{inf.max():.1f}%",
                transform=ax.transAxes, fontsize=7.5, va="bottom", color="#444")
    fig.suptitle("A fifth of the stations account for over half of the extra error when a station is lost (kriging)",
                 x=0.02, ha="left", fontweight="bold", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig6_node_influence")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for w in which:
        globals()[f"fig{w}"]()
