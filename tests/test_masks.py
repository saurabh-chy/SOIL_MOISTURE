"""Basic guarantees of the mask generators, on a small synthetic network."""
import numpy as np
import pandas as pd
import pytest

from failmask import Cube, FailureModel, optimism_gap, realistic_masks
from failmask import masks as MK


@pytest.fixture(scope="module")
def cube():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2010-01-01", "2012-12-31")
    n_loc, n_dep, T = 12, 3, len(dates)
    obs = np.ones((n_loc, n_dep, T), bool)
    for _ in range(60):                                  # station-wide and single-sensor outages
        i, t0, L = rng.integers(n_loc), rng.integers(T - 40), rng.integers(3, 40)
        if rng.random() < 0.5:
            obs[i, :, t0:t0 + L] = False
        else:
            obs[i, rng.integers(n_dep), t0:t0 + L] = False
    V = np.where(obs, 0.25 + 0.05 * rng.standard_normal((n_loc, n_dep, T)), np.nan)
    XY = rng.uniform(0, 1000, (n_loc, 2))
    return Cube(V=V, OBS=obs, INST=np.ones_like(obs), dates=dates, locs=[f"S{i}" for i in range(n_loc)],
                XY=XY, version=np.full((n_loc, n_dep), "x"), depths=[10, 30, 60],
                depth_labels=["10", "30", "60"])


def test_masks_only_hide_recorded_values(cube):
    td, truth, M = realistic_masks(cube, 2011, 2010)
    for m in M.values():
        assert not (m & ~truth).any()


def test_masks_are_matched_in_size(cube):
    td, truth, M = realistic_masks(cube, 2011, 2010)
    k = M["replay"].sum()
    assert M["random_point"].sum() == k
    assert abs(M["random_block"].sum() - k) <= 0.05 * k + 40


def test_replay_copies_donor_outages(cube):
    td, truth, M = realistic_masks(cube, 2011, 2010)
    donor = MK.donor_outages(cube, cube.year_days(2010))[:, :, :len(td)]
    assert np.array_equal(M["replay"], truth & donor)


def test_run_lengths():
    m = np.array([[[0, 1, 1, 0, 1, 1, 1]]], bool)
    assert sorted(MK.run_lengths(m).tolist()) == [2, 3]


def test_modelled_masks_match_count(cube):
    fm = FailureModel().fit(cube, [2010, 2012])
    td, truth, M = realistic_masks(cube, 2011, 2010, failure_model=fm)
    k = M["replay"].sum()
    assert abs(M["modelled"].sum() - k) <= 0.1 * k + 20
    assert not (M["modelled"] & ~truth).any()


def test_optimism_gap():
    assert optimism_gap(0.05, 0.01) == pytest.approx(4.0)
