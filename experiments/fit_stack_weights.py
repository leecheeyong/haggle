"""Fit final stack weights on cached OOF predictions (no holdout use).

Cross-fitted scores are reported for honesty. The deployment weights are then
fitted on all OOF rows (optionally all three seeds stacked), which is the
standard stacking compromise: bases are later retrained on 100% of train.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from blend_compare import cross_fit_linear, score

CACHE = C.EXPERIMENTS / "cache"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", required=True, help="comma separated, in order")
    ap.add_argument("--method", default="nnridge", choices=["equal", "nnridge", "ridge", "convex"])
    ap.add_argument("--seeds", default="11,22,33")
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    seeds = [int(s) for s in args.seeds.split(",")]
    want = args.models.split(",")

    oofs, ys, lys = [], [], []
    for seed in seeds:
        z = np.load(CACHE / f"zoo_{args.tag}_seed{seed}.npz", allow_pickle=True)
        names = list(z["model_names"])
        idx = [names.index(n) for n in want]
        oof = z["oof_log"][:, idx]
        pred, _ = cross_fit_linear(oof, z["log_y"], splits.folds[seed], args.method)
        s = score(pred, z["y"], z["log_y"])
        print(f"seed {seed} cross-fitted {args.method}: {s:.5f}")
        oofs.append(oof)
        ys.append(z["log_y"])
        lys.append(z["log_y"])

    X = np.vstack(oofs)
    y = np.concatenate(ys)
    if args.method == "equal":
        w = np.full(X.shape[1], 1.0 / X.shape[1])
        intercept = 0.0
    else:
        A = np.column_stack([np.ones(len(X)), X])
        coef, _ = nnls(A, y)
        intercept, w = float(coef[0]), coef[1:]
    pred = X @ w + intercept
    print(f"all-OOF rmse(log): {np.sqrt(np.mean((pred - y) ** 2)):.5f}")
    print("intercept:", round(intercept, 5))
    print("weights:", dict(zip(want, np.round(w, 4))))

    out = {
        "tag": args.tag,
        "models": want,
        "method": args.method,
        "intercept": intercept,
        "weights": [float(x) for x in w],
        "seeds": seeds,
    }
    path = C.EXPERIMENTS / "stack_weights.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
