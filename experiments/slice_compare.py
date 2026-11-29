"""Compare a cached stack against eq4 by slice and with a paired bootstrap.

Reads OOF caches only; no refitting and no holdout use.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from blend_compare import cross_fit_linear, score

CACHE = C.EXPERIMENTS / "cache"


def get_preds(tag, seed, models, method, splits, df):
    prefix = "" if tag.startswith("eq4_") else "zoo_"
    z = np.load(CACHE / f"{prefix}{tag}_seed{seed}.npz", allow_pickle=True)
    names = list(z["model_names"])
    idx = [names.index(n) for n in models]
    oof = z["oof_log"][:, idx]
    pred, _ = cross_fit_linear(oof, z["log_y"], splits.folds[seed], method)
    p = np.clip(pred, z["log_y"].min(), z["log_y"].max())
    hours = np.clip(np.expm1(p), 0, 140.7)
    return hours, z["y"]


def group_scores(y, pred, groups):
    sq = (np.log1p(y) - np.log1p(pred)) ** 2
    t = pd.DataFrame({"g": groups, "sq": sq})
    out = t.groupby("g").agg(n=("sq", "size"), rmsle=("sq", lambda s: np.sqrt(s.mean())))
    return out.sort_values("n", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--method", default="nnridge")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    train_df = df.iloc[splits.train_idx].reset_index(drop=True)
    want = args.models.split(",")

    eq4_models = ["ExtraTrees", "HistGB_Native", "HistGB_Deep", "KernelRidge"]
    eq_h, y = get_preds("eq4_unseenfix", args.seed, eq4_models, "equal", splits, df)
    st_h, _ = get_preds(args.tag, args.seed, want, args.method, splits, df)
    print(f"seed {args.seed}: eq4 {C.rmsle(y, eq_h):.5f}  stack {C.rmsle(y, st_h):.5f}")

    for col, bins in [
        ("hours_bucket", None),
        ("project_category", None),
        ("hosting_type", None),
        ("primary_language", None),
    ]:
        groups = train_df[col].fillna("missing").astype(str).values
        if col == "primary_language":
            keep = pd.Series(groups).value_counts()
            keep = set(keep[keep >= 40].index)
            mask = np.array([g in keep for g in groups])
        else:
            mask = np.ones(len(groups), bool)
        a = group_scores(y[mask], eq_h[mask], groups[mask])
        b = group_scores(y[mask], st_h[mask], groups[mask])
        t = a.join(b, lsuffix="_eq4", rsuffix="_stack")
        t["delta"] = t["rmsle_stack"] - t["rmsle_eq4"]
        print(f"\n--- {col} ---")
        print(t.head(14).round(4).to_string())

    rng = np.random.RandomState(7)
    n = len(y)
    diffs = []
    for _ in range(3000):
        i = rng.randint(0, n, n)
        diffs.append(C.rmsle(y[i], st_h[i]) - C.rmsle(y[i], eq_h[i]))
    diffs = np.asarray(diffs)
    print(
        f"\npaired diff (stack - eq4): {diffs.mean():+.5f} "
        f"95% CI [{np.quantile(diffs, .025):+.5f}, {np.quantile(diffs, .975):+.5f}] "
        f"P(stack better)={np.mean(diffs < 0):.3f}"
    )


if __name__ == "__main__":
    main()
