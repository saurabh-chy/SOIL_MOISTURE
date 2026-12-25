"""Official GRIN (Cini et al., 2022) under the paper's masks, on your own computer (GPU or CPU).

Same model, masks, seeds and output rows as notebooks/official_grin_colab.ipynb, but runs locally.
Saves each finished target year and each trained model in --out, so if it stops you just run the
same command again and it carries on.

Windows example (from the SOIL_MOISTURE folder):
    python scripts\\run_grin_official.py --caf D:\\datasets\\caf --oznet D:\\datasets\\oznet --out results_grin

--caf    folder that contains caf_sensors\\Daily\\CAF003.txt
--oznet  folder that contains the OZNET\\... station folders from the ISMN zip (or the zip itself)
"""
import argparse, io, os, sys, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))
from failmask.experiment import make_masks  # noqa: E402
from failmask.features import climatology  # noqa: E402

WIN, STRIDE, SCALE = 36, 12, 10.0
GRIN_ZIP = "https://github.com/Graph-Machine-Learning-Group/grin/archive/refs/heads/main.zip"


def get_grin(where: Path):
    """Download the authors' GRIN code once (no git needed)."""
    root = where / "grin-main"
    if not (root / "lib").exists():
        import requests
        print("Downloading the official GRIN code ...")
        r = requests.get(GRIN_ZIP, timeout=300); r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(where)
    sys.path.insert(0, str(root))
    from lib.nn.models import GRINet
    return GRINet


def adjacency(XY, thr=0.1):
    # same Gaussian-kernel graph as the paper's GRIN-style model (failmask/grin.py)
    D = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))
    sigma = D[np.triu_indices(len(XY), 1)].std()
    A = np.exp(-(D / sigma) ** 2); np.fill_diagonal(A, 0.0); A[A < thr] = 0.0
    for i in range(len(XY)):
        nn_ = np.argsort(D[i])[1:4]
        A[i, nn_] = np.maximum(A[i, nn_], np.exp(-(D[i, nn_] / sigma) ** 2))
    return np.maximum(A, A.T).astype(np.float32)


def year_arrays(cube, C, days, avail):
    X = np.where(avail[:, :, days], (cube.V[:, :, days] - C[:, :, cube.doy[days] - 1]) * SCALE, 0.0)
    return X.transpose(2, 0, 1).astype(np.float32), avail[:, :, days].transpose(2, 0, 1).astype(np.float32)


def new_model(GRINet, A, n_ch, dev, hidden=64):
    return GRINet(adj=A, d_in=n_ch, d_hidden=hidden, d_ff=hidden, ff_dropout=0.0, d_emb=8,
                  merge="mlp", impute_only_holes=True).to(dev)


def train(GRINet, A, cube, C, years, dev, epochs, rate=0.25, lr=1e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = new_model(GRINet, A, cube.V.shape[1], dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    data = [year_arrays(cube, C, cube.year_days(y), cube.OBS) for y in years]
    for ep in range(epochs):
        loss_sum = 0.0
        for X, M in data:
            starts = rng.permutation(np.arange(0, len(X) - WIN + 1, 4))
            for b in range(0, len(starts), 16):
                idx = starts[b:b + 16]
                x = np.stack([X[s:s + WIN] for s in idx]); m = np.stack([M[s:s + WIN] for s in idx])
                hide = (rng.random(m.shape) < rate) & (m > 0)
                m_in = m * ~hide
                imp, preds = model(torch.tensor(x * m_in, device=dev), mask=torch.tensor(m_in > 0, device=dev))
                tgt = torch.tensor(x, device=dev); w = torch.tensor(hide, device=dev, dtype=torch.float)
                l1 = lambda o: (torch.abs(o - tgt) * w).sum() / w.sum().clamp(min=1)
                loss = l1(imp) + sum(l1(p) for p in preds)
                opt.zero_grad(); loss.backward(); opt.step(); loss_sum += loss.item()
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  epoch {ep}: loss {loss_sum:.2f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict_year(model, cube, C, days, avail, dev):
    X, M = year_arrays(cube, C, days, avail)
    T = len(X); S = np.zeros_like(X); Nn = np.zeros_like(X)
    starts = list(range(0, T - WIN + 1, STRIDE)); starts += [T - WIN] if starts[-1] != T - WIN else []
    for s in starts:
        out = model(torch.tensor(X[None, s:s + WIN] * M[None, s:s + WIN], device=dev),
                    mask=torch.tensor(M[None, s:s + WIN] > 0, device=dev))
        out = out[0] if isinstance(out, (tuple, list)) else out
        S[s:s + WIN] += out[0].cpu().numpy(); Nn[s:s + WIN] += 1
    P = (S / Nn) / SCALE
    return P.transpose(1, 2, 0) + C[:, :, cube.doy[days] - 1]


def run_network(GRINet, cube, targets, pool, out_dir, dev, epochs):
    A = adjacency(cube.XY)
    os.makedirs(out_dir, exist_ok=True)
    for tg in targets:
        out_csv = f"{out_dir}/rows_{tg}_grin_official.csv"
        if os.path.exists(out_csv):
            print(f"{tg} already done, skipping"); continue
        t0 = time.time()
        train_years = [y for y in pool if y != tg]
        C = climatology(cube, np.concatenate([cube.year_days(y) for y in sorted(set(cube.year.tolist())) if y != tg]))
        ckpt = f"{out_dir}/model_{tg}.pt"
        if os.path.exists(ckpt):
            model = new_model(GRINet, A, cube.V.shape[1], dev)
            model.load_state_dict(torch.load(ckpt, map_location=dev)); model.eval()
            print(f"{tg}: loaded saved model")
        else:
            print(f"{tg}: training ({epochs} epochs)")
            model = train(GRINet, A, cube, C, train_years, dev, epochs)
            torch.save(model.state_dict(), ckpt)
        rows = []
        for dn in train_years:
            td, truth, Ms, k = make_masks(cube, tg, dn)
            for name, m in Ms.items():
                avail = np.zeros(cube.OBS.shape, bool); avail[:, :, td] = truth & ~m
                P = predict_year(model, cube, C, td, avail, dev)
                l, j, ti = np.nonzero(m); y = cube.V[:, :, td][l, j, ti]; e = P[l, j, ti] - y
                mtype = "replay" if name == "replay" else name.rsplit("_", 1)[0]
                for d in range(len(cube.depths)):
                    s = j == d
                    rows.append(dict(target=tg, donor=dn, mask=mtype, mask_id=name, method="GRIN (official)",
                                     depth=cube.depth_labels[d], n=int(s.sum()), sse=float((e[s] ** 2).sum()),
                                     sae=float(np.abs(e[s]).sum()), se=float(e[s].sum()), missrate=k / truth.sum()))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"{tg} done in {time.time() - t0:.0f}s  -> {out_csv}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caf", help="Cook Farm folder (contains caf_sensors)")
    ap.add_argument("--oznet", help="OZNET folder or ISMN zip")
    ap.add_argument("--out", default="results_grin")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--targets", type=int, nargs="*", help="only these target years (for a quick test)")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    print("torch", torch.__version__, "device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    if dev.type == "cpu" and not a.cpu:
        print("WARNING: no GPU found by PyTorch - it will be very slow. See README (install CUDA PyTorch).")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    GRINet = get_grin(out)

    if a.caf:
        from failmask.caf import load_caf
        caf = load_caf(a.caf)
        tg = a.targets or [2012, 2013, 2014, 2015]
        run_network(GRINet, caf, [t for t in tg if 2012 <= t <= 2015], [2011, 2012, 2013, 2014, 2015],
                    str(out), dev, a.epochs)
    if a.oznet:
        from failmask.ismn_net import load_ismn_network
        src = Path(a.oznet)
        if src.suffix.lower() == ".zip":
            dst = out / "oznet_data"
            if not dst.exists():
                print("Unzipping OZNET ..."); zipfile.ZipFile(src).extractall(dst)
            src = dst
        oz = load_ismn_network(str(src))
        tg = a.targets or [2007, 2008, 2009, 2010]
        run_network(GRINet, oz, [t for t in tg if 2007 <= t <= 2010], [2006, 2007, 2008, 2009, 2010],
                    str(out / "oznet"), dev, a.epochs)
    print("\nFinished. Zip the rows_*_grin_official.csv files in", out, "and", out / "oznet", "and attach them in the chat.")


if __name__ == "__main__":
    main()
