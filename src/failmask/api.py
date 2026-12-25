"""High-level API: realistic test masks for any network in three lines.

    from failmask import load_ismn_network, realistic_masks
    cube = load_ismn_network("path/to/ismn_download", network="SCAN", slots="auto")
    masks = realistic_masks(cube, target_year=2015, donor_year=2014)

Every mask hides only recorded values, and all mask types hide the same number of cells, so errors
under them can be compared directly.
"""
from __future__ import annotations

import numpy as np

from . import masks as MK


def realistic_masks(cube, target_year: int, donor_year: int, kinds=("random_point", "random_block", "replay"),
                    seed: int = 0, failure_model=None):
    """Matched test masks for one target year.

    Returns (days, truth, masks): the target-year day indices, the recorded-value array for those days,
    and a dict of boolean masks shaped like truth. "replay" copies the donor year's real outages;
    "random_point" and "random_block" hide the same number of recorded cells, the latter with outage
    lengths drawn from the donor year. If a fitted FailureModel is given, "modelled" adds outages
    simulated from it at the same count.
    """
    td, dd = cube.year_days(target_year), cube.year_days(donor_year)
    n = min(len(td), len(dd))
    td, dd = td[:n], dd[:n]
    truth = cube.OBS[:, :, td]
    donor_miss = MK.donor_outages(cube, dd)
    rep = MK.replay(truth, donor_miss)
    k = int(rep.sum())
    rng = np.random.default_rng(seed)
    out = {}
    if "replay" in kinds:
        out["replay"] = rep
    if "random_point" in kinds:
        out["random_point"] = MK.random_point(truth, k, rng)
    if "random_block" in kinds:
        out["random_block"] = MK.random_block(truth, k, MK.run_lengths(donor_miss), rng)
    if failure_model is not None:
        out["modelled"] = failure_model.matched(cube, td, truth, k, rng)
    return td, truth, out


def optimism_gap(rmse_realistic: float, rmse_random_point: float) -> float:
    """How much better a method looks under random point masks: RMSE ratio minus one."""
    return rmse_realistic / rmse_random_point - 1
