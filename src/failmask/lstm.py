"""ST-GapFill-style reconstruction: correlation-selected neighbours + bidirectional LSTM.

Follows the idea of Wang et al. (2026, HESS): pick the most correlated auxiliary stations,
then let a recurrent network combine the target's own history with its neighbours over a
time window. For each target station x depth x day we feed a 31-day window centred on the
day, with the target's own anomaly (hidden at the centre), its availability flag, the
anomalies and flags of its k most correlated neighbours at the same depth, and seasonal terms.
The network predicts the anomaly from climatology at the centre day.
"""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

HALF = 15          # window = 2*HALF + 1 days
K_NEIGH = 5


def select_neighbours(cube, train_days: np.ndarray, C: np.ndarray, k: int = K_NEIGH, min_overlap: int = 100):
    """For every station x depth, the k other stations at the same depth with highest anomaly correlation."""
    n_loc, n_dep = cube.V.shape[:2]
    doy = cube.doy
    an = cube.V[:, :, train_days] - C[:, :, doy[train_days] - 1]
    nb = np.zeros((n_loc, n_dep, k), dtype=int)
    for j in range(n_dep):
        X = an[:, j, :]
        for i in range(n_loc):
            r = np.full(n_loc, -np.inf)
            for q in range(n_loc):
                if q == i:
                    continue
                ok = ~np.isnan(X[i]) & ~np.isnan(X[q])
                if ok.sum() >= min_overlap:
                    r[q] = np.corrcoef(X[i, ok], X[q, ok])[0, 1]
            order = np.argsort(-r)
            nb[i, j] = order[:k]
    return nb


def build_sequences(cube, C: np.ndarray, avail: np.ndarray, nb: np.ndarray, l, j, t):
    """Input tensors (n, 31, 2 + 2k + 2) for cells (l, j, t); t are absolute day indices."""
    n_day = cube.V.shape[-1]
    doy = cube.doy
    offs = np.arange(-HALF, HALF + 1)
    tt = np.clip(t[:, None] + offs[None, :], 0, n_day - 1)           # (n, W)
    valid_t = ((t[:, None] + offs[None, :]) >= 0) & ((t[:, None] + offs[None, :]) < n_day)

    def anom_and_flag(ll):
        # ll: (n,) station index per sample, same depth j
        v = cube.V[ll[:, None], j[:, None], tt]
        c = C[ll[:, None], j[:, None], doy[tt] - 1]
        a = avail[ll[:, None], j[:, None], tt] & valid_t
        x = np.where(a, v - c, 0.0)
        return x, a.astype(np.float32)

    own_x, own_f = anom_and_flag(l)
    own_x[:, HALF] = 0.0                                              # target value always hidden
    own_f[:, HALF] = 0.0
    feats = [own_x, own_f]
    for q in range(nb.shape[-1]):
        x, f = anom_and_flag(nb[l, j, q])
        feats += [x, f]
    ang = 2 * np.pi * doy[tt] / 365.0
    feats += [np.sin(ang), np.cos(ang)]
    X = np.stack(feats, -1).astype(np.float32)
    X[..., 0:-2:2] *= 10.0                                            # scale anomalies (~0.05) to ~0.5
    return X


def make_model(n_feat: int):
    import tensorflow as tf
    tf.random.set_seed(0)
    inp = tf.keras.Input(shape=(2 * HALF + 1, n_feat))
    h = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))(inp)
    h = tf.keras.layers.Dense(32, activation="relu")(h)
    out = tf.keras.layers.Dense(1)(h)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return m


class LSTMGapFill:
    def __init__(self, cube, C: np.ndarray, nb: np.ndarray):
        self.cube, self.C, self.nb = cube, C, nb
        self.model = None

    def fit(self, train_years, mask_fn, n_samples: int = 80000, epochs: int = 6, seed: int = 0, verbose: int = 0):
        """mask_fn(truth, year, rng) -> mask of cells to hide in that training year."""
        cube = self.cube
        rng = np.random.default_rng(seed)
        Xs, ys = [], []
        per_year = n_samples // len(train_years)
        for y in train_years:
            d = cube.year_days(y)
            truth = cube.OBS[:, :, d]
            m = mask_fn(truth, y, rng)
            avail = np.zeros(cube.OBS.shape, bool)
            avail[:, :, d] = truth & ~m
            l, j, ti = np.nonzero(m)
            if len(l) > per_year:
                s = rng.choice(len(l), per_year, replace=False)
                l, j, ti = l[s], j[s], ti[s]
            t = d[ti]
            Xs.append(build_sequences(cube, self.C, avail, self.nb, l, j, t))
            ys.append((cube.V[l, j, t] - self.C[l, j, cube.doy[t] - 1]) * 10.0)
        X = np.concatenate(Xs)
        y = np.concatenate(ys).astype(np.float32)
        self.model = make_model(X.shape[-1])
        self.model.fit(X, y, epochs=epochs, batch_size=512, verbose=verbose, validation_split=0.1)
        return self

    def predict_cells(self, avail: np.ndarray, l, j, t, batch: int = 4096):
        X = build_sequences(self.cube, self.C, avail, self.nb, l, j, t)
        a = self.model.predict(X, batch_size=batch, verbose=0)[:, 0] / 10.0
        return self.C[l, j, self.cube.doy[t] - 1] + a
