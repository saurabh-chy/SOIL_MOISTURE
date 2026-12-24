"""Run the random vs realistic mask experiment on Cook Farm.

Usage:
    python scripts/run_mask_experiment.py --raw data/raw/caf --targets 2012 2013 2014 2015 \
        --methods climatology persistence IDW "IDW anomaly" kriging "boosted trees" LSTM

Each target year is saved separately to results/rows_<target>.csv, so the run can be split
into several shorter jobs.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from failmask.caf import load_caf  # noqa: E402
from failmask.ismn_net import load_ismn_network  # noqa: E402
from failmask.experiment import ALL_METHODS, run_target  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--network", choices=["caf", "oznet"], default="caf")
ap.add_argument("--raw", default="data/raw/caf", help="unpacked CAF folder, or unpacked ISMN download for OZNET")
ap.add_argument("--pool", nargs="+", type=int, default=[2011, 2012, 2013, 2014, 2015], help="years used as donors/training")
ap.add_argument("--targets", nargs="+", type=int, default=[2012, 2013, 2014, 2015])
ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
ap.add_argument("--out", default="results")
ap.add_argument("--tag", default="")
args = ap.parse_args()

cube = load_caf(args.raw) if args.network == "caf" else load_ismn_network(args.raw)
Path(args.out).mkdir(parents=True, exist_ok=True)
for tg in args.targets:
    df = run_target(cube, tg, methods=args.methods, pool=args.pool)
    f = Path(args.out) / f"rows_{tg}{args.tag}.csv"
    df.to_csv(f, index=False)
    print("saved", f, flush=True)
