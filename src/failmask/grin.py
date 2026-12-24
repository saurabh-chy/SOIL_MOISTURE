"""GRIN-style graph recurrent imputation (TensorFlow re-implementation).

Follows the design of GRIN (Cini, Marisca & Alippi, 2022, "Filling the G_ap_s"):
nodes are stations, channels are depths. Each direction runs a graph-convolutional GRU over
time. At every step the hidden state first imputes the missing channels (first stage), then a
spatial decoder refines them with message passing from neighbouring stations (second stage);
the completed input updates the recurrent state. Forward and backward passes are merged by a
final read-out. The loss is computed only on values hidden during training.

This is not the authors' code. Differences: TensorFlow instead of PyTorch; one diffusion step
in the graph convolutions; Gaussian-kernel adjacency from station coordinates; inputs are
anomalies from station climatology.
"""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

WIN = 36
STRIDE = 12
SCALE = 10.0


def adjacency(XY: np.ndarray, thr: float = 0.1) -> np.ndarray:
    D = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))
    sigma = D[np.triu_indices(len(XY), 1)].std()
    A = np.exp(-(D / sigma) ** 2)
    np.fill_diagonal(A, 0.0)
    A[A < thr] = 0.0
    # make sure every node has at least its 3 nearest neighbours
    for i in range(len(XY)):
        nn = np.argsort(D[i])[1:4]
        A[i, nn] = np.maximum(A[i, nn], np.exp(-(D[i, nn] / sigma) ** 2))
    A = np.maximum(A, A.T)
    return (A / A.sum(1, keepdims=True)).astype(np.float32)


class GraphGRU(tf.keras.layers.Layer):
    def __init__(self, hidden, A, **kw):
        super().__init__(**kw)
        self.h, self.A = hidden, tf.constant(A)
        self.gates = tf.keras.layers.Dense(2 * hidden)
        self.gates_nb = tf.keras.layers.Dense(2 * hidden, use_bias=False)
        self.cand = tf.keras.layers.Dense(hidden)
        self.cand_nb = tf.keras.layers.Dense(hidden, use_bias=False)

    def _gc(self, x, d, dn):
        return d(x) + dn(tf.einsum("ij,bjf->bif", self.A, x))

    def call(self, x, h):
        zr = tf.sigmoid(self._gc(tf.concat([x, h], -1), self.gates, self.gates_nb))
        z, r = tf.split(zr, 2, -1)
        c = tf.tanh(self._gc(tf.concat([x, r * h], -1), self.cand, self.cand_nb))
        return (1 - z) * h + z * c


class Direction(tf.keras.layers.Layer):
    def __init__(self, hidden, n_ch, A, **kw):
        super().__init__(**kw)
        self.hidden, self.A = hidden, tf.constant(A)
        self.first = tf.keras.layers.Dense(n_ch)
        self.sp1 = tf.keras.layers.Dense(hidden, activation="relu")
        self.second = tf.keras.layers.Dense(n_ch)
        self.cell = GraphGRU(hidden, A)

    def call(self, X, M, U):
        B, T, N = tf.shape(X)[0], X.shape[1], X.shape[2]
        h = tf.zeros((B, N, self.hidden))
        outs1, outs2, reps = [], [], []
        for t in range(T):
            x, m, u = X[:, t], M[:, t], U[:, t]
            x1 = self.first(h)
            xf = m * x + (1 - m) * x1
            msg = tf.einsum("ij,bjf->bif", self.A, tf.concat([xf, m, h], -1))
            s = self.sp1(tf.concat([msg, h], -1))
            x2 = self.second(tf.concat([s, h], -1))
            xf2 = m * x + (1 - m) * x2
            outs1.append(x1)
            outs2.append(x2)
            reps.append(tf.concat([s, h], -1))
            h = self.cell(tf.concat([xf2, m, u], -1), h)
        return tf.stack(outs1, 1), tf.stack(outs2, 1), tf.stack(reps, 1)


class GRIN(tf.keras.Model):
    def __init__(self, A, n_ch, hidden=32):
        super().__init__()
        self.fwd = Direction(hidden, n_ch, A)
        self.bwd = Direction(hidden, n_ch, A)
        self.read = tf.keras.Sequential([tf.keras.layers.Dense(hidden, activation="relu"), tf.keras.layers.Dense(n_ch)])

    def call(self, inputs):
        X, M, U = inputs
        f1, f2, fr = self.fwd(X, M, U)
        b1, b2, br = self.bwd(X[:, ::-1], M[:, ::-1], U[:, ::-1])
        b1, b2, br = b1[:, ::-1], b2[:, ::-1], br[:, ::-1]
        out = self.read(tf.concat([fr, br, f2, b2], -1))
        return out, f1, f2, b1, b2


def _windows(n_day, win=WIN, stride=STRIDE):
    starts = list(range(0, max(1, n_day - win + 1), stride))
    if starts[-1] + win < n_day:
        starts.append(n_day - win)
    return starts


class GRINImputer:
    def __init__(self, cube, C, hidden=32, seed=0):
        self.cube, self.C = cube, C
        self.A = adjacency(cube.XY)
        self.hidden, self.seed = hidden, seed
        self.model = None

    def _arrays(self, days, avail):
        """X (anomaly*SCALE, 0 where unavailable), M (availability), U (seasonal), as (T, N, C) arrays."""
        cube = self.cube
        doy = cube.doy[days]
        clim = self.C[:, :, doy - 1]
        V = cube.V[:, :, days]
        A = avail[:, :, days]
        X = np.where(A, (V - clim) * SCALE, 0.0).transpose(2, 0, 1).astype(np.float32)
        M = A.transpose(2, 0, 1).astype(np.float32)
        ang = 2 * np.pi * doy / 365.0
        U = np.broadcast_to(np.stack([np.sin(ang), np.cos(ang)], -1)[:, None, :], (len(days), V.shape[0], 2)).astype(np.float32)
        Y = np.where(cube.OBS[:, :, days], (V - clim) * SCALE, 0.0).transpose(2, 0, 1).astype(np.float32)
        return X, M, U, Y

    def fit(self, train_years, rate=0.25, reps=4, epochs=30, batch=16, lr=2e-3, verbose=0):
        """Usual practice: hide a random share of recorded values in each training window."""
        cube = self.cube
        rng = np.random.default_rng(self.seed)
        Xs, Ms, Us, Ys, Es = [], [], [], [], []
        for y in train_years:
            d = cube.year_days(y)
            obs = np.zeros(cube.OBS.shape, bool)
            obs[:, :, d] = cube.OBS[:, :, d]
            X, M, U, Y = self._arrays(d, obs)
            for s in _windows(len(d)):
                for _ in range(reps):
                    sl = slice(s, s + WIN)
                    hide = (rng.random(M[sl].shape) < rate) & (M[sl] > 0)
                    Ms.append(M[sl] * ~hide)
                    Xs.append(X[sl] * ~hide)
                    Us.append(U[sl])
                    Ys.append(Y[sl])
                    Es.append(hide.astype(np.float32))
        X, M, U, Y, E = map(np.stack, (Xs, Ms, Us, Ys, Es))
        tf.random.set_seed(self.seed)
        self.model = GRIN(self.A, X.shape[-1], self.hidden)
        opt = tf.keras.optimizers.Adam(lr)

        @tf.function
        def step(x, m, u, y, e):
            with tf.GradientTape() as tape:
                outs = self.model((x, m, u), training=True)
                den = tf.reduce_sum(e) + 1e-6
                loss = sum(tf.reduce_sum(tf.abs(o - y) * e) / den for o in outs)
            g = tape.gradient(loss, self.model.trainable_variables)
            opt.apply_gradients(zip(g, self.model.trainable_variables))
            return loss

        n = len(X)
        for ep in range(epochs):
            perm = rng.permutation(n)
            tot = 0.0
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                tot += float(step(X[b], M[b], U[b], Y[b], E[b])) * len(b)
            if verbose:
                print(f"epoch {ep + 1}: loss {tot / n:.4f}", flush=True)
        return self

    def predict_year(self, days, avail):
        """Prediction (n_loc, n_ch, len(days)) in water-content units, averaging overlapping windows."""
        X, M, U, _ = self._arrays(days, avail)
        T = len(days)
        acc = np.zeros(X.shape, np.float64)
        cnt = np.zeros(X.shape[:1] + (1, 1))
        starts = _windows(T)
        xb = np.stack([X[s:s + WIN] for s in starts])
        mb = np.stack([M[s:s + WIN] for s in starts])
        ub = np.stack([U[s:s + WIN] for s in starts])
        out = self.model((xb, mb, ub))[0].numpy()
        for k, s in enumerate(starts):
            acc[s:s + WIN] += out[k]
            cnt[s:s + WIN] += 1
        pred = (acc / cnt) / SCALE                                    # (T, N, C) anomalies
        clim = self.C[:, :, self.cube.doy[days] - 1]
        return clim + pred.transpose(1, 2, 0)
