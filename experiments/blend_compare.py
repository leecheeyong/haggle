"""Compare blend/stack methods on cached OOF predictions (no retraining)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

HOURS_CAP = 140.7


def equal_w(oof, y):
    n = oof.shape[1]
    return np.full(n, 1.0 / n)


def convex_w(oof, y):
    n = oof.shape[1]
    w0 = np.full(n, 1.0 / n)
    starts = [w0]
    try:
        wn, _ = nnls(oof, y)
        if wn.sum() > 0:
            starts.append(wn / wn.sum())
    except Exception:
        pass
    cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n
    best_w, best = w0, float(np.sqrt(np.mean((oof @ w0 - y) ** 2)))
    for s0 in starts:
        res = minimize(
            lambda w: float(np.sqrt(np.mean((oof @ w - y) ** 2))),
            s0,
            method="SLSQP",
            bounds=bounds,
            constraints=[cons],
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if res.success and res.fun < best:
            best, best_w = res.fun, res.x
    best_w = np.clip(best_w, 0, 1)
    return best_w / best_w.sum() if best_w.sum() > 0 else w0


def greedy_w(oof, y, n_iter=60):
    """Caruana-style forward selection with replacement (weights sum to 1)."""
    m = oof.shape[1]
    counts = np.zeros(m)
    errs = np.mean((oof - y[:, None]) ** 2, axis=0)
    j0 = int(np.argmin(errs))
    counts[j0] = 1.0
    current = oof[:, j0].copy()
    t = 1
    for _ in range(max(0, n_iter - 1)):
        cand = (current[:, None] * t + oof) / (t + 1)
        scores = np.mean((cand - y[:, None]) ** 2, axis=0)
        j = int(np.argmin(scores))
        counts[j] += 1.0
        current = (current * t + oof[:, j]) / (t + 1)
        t += 1
    return counts / counts.sum()


def cross_fit_linear(oof, y, folds, method):
    pred = np.zeros(len(y))
    weights = []
    for tr, va in folds:
        if method == "equal":
            w = equal_w(oof[tr], y[tr])
            pred[va] = oof[va] @ w
            weights.append(w)
        elif method == "greedy":
            w = greedy_w(oof[tr], y[tr])
            pred[va] = oof[va] @ w
            weights.append(w)
        elif method == "convex":
            w = convex_w(oof[tr], y[tr])
            pred[va] = oof[va] @ w
            weights.append(w)
        elif method == "ridge":
            m = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(oof[tr], y[tr])
            pred[va] = m.predict(oof[va])
            weights.append(np.r_[m.intercept_, m.coef_])
        elif method == "nnridge":
            A = np.column_stack([np.ones(len(tr)), oof[tr]])
            coef, _ = nnls(A, y[tr])
            pred[va] = coef[0] + oof[va] @ coef[1:]
            weights.append(coef)
    return pred, np.asarray(weights)


def score(pred_log, y, log_y):
    p = np.clip(pred_log, log_y.min(), log_y.max())
    return C.rmsle(y, np.clip(np.expm1(p), 0, HOURS_CAP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    df = C.load_train()
    splits = C.build_splits(df)
    methods = ["equal", "convex", "ridge", "nnridge"]
    out = {m: [] for m in methods}
    for seed in C.CV_SEEDS:
        z = np.load(C.EXPERIMENTS / "cache" / f"{args.tag}_seed{seed}.npz", allow_pickle=True)
        oof, y, ly = z["oof_log"], z["y"], z["log_y"]
        print(f"\n{args.tag} seed {seed} models={list(z['model_names'])}")
        for m in methods:
            pred, w = cross_fit_linear(oof, ly, splits.folds[seed], m)
            s = score(pred, y, ly)
            out[m].append(s)
            print(f"  {m:<8} {s:.5f}")
            if m == "convex":
                print("    mean weights:", np.round(w.mean(axis=0), 3))
    print("\nmeans:")
    for m in methods:
        print(f"  {m:<8} {np.mean(out[m]):.5f}  seeds={[round(x,5) for x in out[m]]}")
    C.append_experiment(
        dict(
            exp_id=f"blend_{args.tag}",
            tag=args.tag,
            change="blend method comparison on cached OOF",
            cv_seed="11,22,33",
            mean_blend_rmsle=min(np.mean(v) for v in out.values()),
            seed_11="", seed_22="", seed_33="",
            delta_vs_baseline="",
            runtime_s=0,
            model_size_mb="",
            accepted="",
            notes="; ".join(f"{m}={np.mean(v):.5f}" for m, v in out.items()),
        )
    )


if __name__ == "__main__":
    main()
