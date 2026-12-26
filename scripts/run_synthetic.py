"""Synthetic known-truth test: does scoring only where readings exist bias the evaluation?

A synthetic soil-water field is built on the Cook Farm geometry (42 stations x 5 depths, 2011-2015):
truth = real station climatology + a network-wide anomaly + a spatially correlated local anomaly, each an
AR(1) process whose standard deviation and lag-1 autocorrelation match the real Cook Farm anomalies per depth.
Failures are simulated with the two-level Markov model fitted to the real record, with outage start
probabilities multiplied by exp(beta * z_t), where z_t is the standardised network wetness anomaly, so that
failures are missing not at random. Twenty synthetic fields per scenario (argument 1; the first five are the original run). Scenarios: beta = 0 (unrelated to wetness), log(1.16) (the effect
estimated at Cook Farm) and log(3) (strong).

For each target/donor pair, every method is scored three ways:
  random point  hide recorded cells at random (current practice), score there
  replay        hide recorded cells with the donor year's outage pattern, score there (our protocol)
  true gaps     reconstruct the cells that actually failed in the target year, score against the known truth
                (impossible with real data)
If replay RMSE is close to true-gap RMSE, the replay protocol measures the real task without bias.

    python scripts/run_synthetic.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failmask import masks as MK  # noqa: E402
from failmask.caf import Cube, load_caf  # noqa: E402
from failmask.experiment import make_masks, train_boosted  # noqa: E402
from failmask.failmodel import FailureModel  # noqa: E402
from failmask.features import climatology, design_matrix, features, idw_weights  # noqa: E402
from failmask.kriging import ResidualKriging, fit_variograms  # noqa: E402

POOL = [2011, 2012, 2013, 2014, 2015]
TARGETS = [2012, 2013, 2014, 2015]
RANGE_M = 150.0
real = load_caf("data/raw/caf")
n_loc, n_dep, _ = real.V.shape
days = np.concatenate([real.year_days(y) for y in POOL])
Creal = climatology(real, days)

# real anomaly statistics per depth
stats = []
for j in range(n_dep):
    dev = np.where(real.OBS[:, j, days], real.V[:, j, days] - Creal[:, j, real.doy[days] - 1], np.nan)
    reg = np.nanmean(dev, 0)
    loc = dev - reg
    r = pd.Series(reg).dropna()
    lag = [pd.Series(loc[i]).autocorr() for i in range(n_loc)]
    stats.append(dict(sd_reg=np.nanstd(reg), sd_loc=np.nanstd(loc), ac_reg=r.autocorr(),
                      ac_loc=np.nanmean(lag)))
stats = pd.DataFrame(stats)
print(stats.round(3))

d = np.linalg.norm(real.XY[:, None] - real.XY[None], axis=2)
L = np.linalg.cholesky(np.exp(-d / RANGE_M) + 1e-6 * np.eye(n_loc))
fm = FailureModel().fit(real, POOL)


def synth_truth(rng):
    T = len(days)
    V = np.zeros((n_loc, n_dep, T))
    reg_all = np.zeros((n_dep, T))
    shared = rng.standard_normal(T)                      # common weather driver, shared across depths
    for j in range(n_dep):
        s = stats.iloc[j]
        e = 0.7 * shared + np.sqrt(1 - 0.7 ** 2) * rng.standard_normal(T)
        reg = np.zeros(T)
        for t in range(1, T):
            reg[t] = s.ac_reg * reg[t - 1] + np.sqrt(1 - s.ac_reg ** 2) * e[t]
        reg_all[j] = reg * s.sd_reg
        loc = np.zeros((n_loc, T))
        for t in range(1, T):
            loc[:, t] = s.ac_loc * loc[:, t - 1] + np.sqrt(1 - s.ac_loc ** 2) * (L @ rng.standard_normal(n_loc))
        V[:, j, :] = Creal[:, j, real.doy[days] - 1] + reg_all[j][None, :] + s.sd_loc * loc
    z = reg_all.mean(0)
    return V, (z - z.mean()) / z.std()


def synth_fail(z, beta, rng):
    """Two-level Markov failures over all days, start probabilities scaled by exp(beta * z)."""
    T = len(days)
    month = real.dates.month.values[days] - 1
    mult = np.exp(beta * z)
    mult /= mult.mean()
    st = np.zeros(n_loc, bool)
    se = np.zeros((n_loc, n_dep), bool)
    out = np.zeros((n_loc, n_dep, T), bool)
    for t in range(-90, T):
        mo = month[t % T]
        f = mult[max(t, 0)]
        st = np.where(st, rng.random(n_loc) > fm.st_end, rng.random(n_loc) < np.minimum(fm.st_start[:, mo] * f, 0.5))
        se = np.where(se, rng.random((n_loc, n_dep)) > fm.se_end,
                      rng.random((n_loc, n_dep)) < np.minimum(fm.se_start[:, :, mo] * f, 0.5))
        if t >= 0:
            out[:, :, t] = st[:, None] | se
    return out


def run(beta, seed):
    rng = np.random.default_rng(seed)
    V, z = synth_truth(rng)
    fail = synth_fail(z, beta, rng)
    dates = real.dates[days]
    cube = Cube(V=np.where(fail, np.nan, V), OBS=~fail, INST=np.ones_like(fail), dates=dates, locs=real.locs,
                XY=real.XY, version=real.version)
    rows = []
    W = idw_weights(cube.XY)
    for tg in TARGETS:
        P = [y for y in POOL if y != tg]
        tdays = np.concatenate([cube.year_days(y) for y in POOL if y != tg])
        C = climatology(cube, tdays)
        boosted = train_boosted(cube, P, C, W)
        krig = ResidualKriging(cube, C, fit_variograms(cube, tdays, C))
        for dn in P:
            td, truth, M, k = make_masks(cube, tg, dn, seeds=(0,))
            Ms = {"random point": M["random_point_0"], "replay": M["replay"], "true gaps": None}
            for name, m in Ms.items():
                if m is None:                                  # the real task: reconstruct actual failures
                    sel = ~truth
                    avail_t = truth
                else:
                    sel = m
                    avail_t = truth & ~m
                av = np.zeros(cube.OBS.shape, bool)
                av[:, :, td] = avail_t
                F = features(cube, td, av, C, W)
                l, j, ti = np.nonzero(sel)
                y = V[:, :, td][l, j, ti]                      # known truth everywhere
                preds = {"climatology": F["clim"][l, j, ti], "persistence": F["per"][l, j, ti],
                         "IDW anomaly": F["idwa"][l, j, ti]}
                X, _ = design_matrix(cube, F, sel, td)
                preds["boosted trees"] = boosted.predict(X)
                kp, _ = krig.predict(td, av)
                preds["kriging"] = kp[l, j, ti]
                for meth, p in preds.items():
                    rows.append(dict(beta=beta, seed=seed, target=tg, donor=dn, mask=name, method=meth,
                                     n=len(y), sse=float(((p - y) ** 2).sum()),
                                     zbar=float(z[td][ti].mean())))
    return rows, fail.mean()


N_FIELDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20   # independent synthetic fields per scenario
parts = Path("results/synthetic_parts"); parts.mkdir(parents=True, exist_ok=True)
t0 = time.time()
allrows = []
for beta in [0.0, np.log(1.16), np.log(3.0)]:
    for seed in range(11, 11 + N_FIELDS):            # seeds 11-15 are the original five fields
        f = parts / f"beta{beta:.4f}_seed{seed}.csv"
        if f.exists():                               # resume: fields already done are reused
            allrows += pd.read_csv(f).to_dict("records"); continue
        r, miss = run(beta, seed=seed)
        pd.DataFrame(r).to_csv(f, index=False)
        allrows += r
        print(f"beta={beta:.2f} seed={seed}: missing share {miss:.2f}, {time.time() - t0:.0f}s", flush=True)
R = pd.DataFrame(allrows)
R.to_csv("results/synthetic_rows.csv", index=False)
g = R.groupby(["beta", "method", "mask"])[["sse", "n"]].sum()
rm = np.sqrt(g.sse / g.n).unstack("mask")
rm["replay_vs_true"] = rm["replay"] / rm["true gaps"] - 1
rm["point_vs_true"] = rm["random point"] / rm["true gaps"] - 1
zb = R.groupby(["beta", "mask"]).apply(lambda x: np.average(x.zbar, weights=x.n), include_groups=False).unstack()
rm = rm.round(4)
rm.to_csv("results/synthetic_summary.csv")
per = R.groupby(["beta", "seed", "method", "mask"])[["sse", "n"]].sum()
pr = np.sqrt(per.sse / per.n).unstack("mask")
pr["replay_vs_true"] = pr["replay"] / pr["true gaps"] - 1
rng_ = pr.groupby(["beta", "method"]).replay_vs_true.agg(["min", "max"]).round(3)
rng_.to_csv("results/synthetic_replay_vs_true_range.csv")
print(rng_)
zb.round(3).to_csv("results/synthetic_wetness_of_scored_cells.csv")
print(rm, "\nmean wetness z of scored cells\n", zb.round(3))
