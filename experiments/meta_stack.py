"""Cross-fitted meta-model on base OOF predictions plus a few regime features.

The base predictions are already out-of-fold, and the meta-model is fitted on
the other folds only, so no row is scored by a meta-model that saw it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from blend_compare import score

CACHE = C.EXPERIMENTS / "cache"

META_NUM = [
    "num_commits",
    "active_commit_days",
    "project_span_days",
    "lines_of_code",
    "num_source_files",
    "asset_size_mb",
    "readme_word_count",
    "num_dependencies",
    "num_test_files",
    "stars",
]
META_CAT = ["project_category", "hosting_type", "primary_language", "framework"]


def meta_features(df: pd.DataFrame) -> np.ndarray:
    out = []
    for c in META_NUM:
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        out.append(np.log1p(v.clip(lower=0)).to_numpy())
    for c in META_CAT:
        out.append(pd.factorize(df[c].fillna("missing").astype(str))[0].astype(float))
    return np.column_stack(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="eq4_unseenfix")
    ap.add_argument("--models", default="")
    ap.add_argument("--meta", default="hgb", choices=["hgb", "ridge"])
    ap.add_argument("--with-features", action="store_true")
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    train_df = df.iloc[splits.train_idx].reset_index(drop=True)
    feats = meta_features(train_df)
    prefix = "" if args.tag.startswith("eq4_") else "zoo_"

    all_scores = []
    for seed in C.CV_SEEDS:
        z = np.load(CACHE / f"{prefix}{args.tag}_seed{seed}.npz", allow_pickle=True)
        oof = z["oof_log"]
        names = [str(n) for n in z["model_names"]]
        if args.models:
            idx = [names.index(n) for n in args.models.split(",")]
            oof = oof[:, idx]
        X = np.column_stack([oof, feats]) if args.with_features else oof
        ly = z["log_y"]
        pred = np.zeros(len(ly))
        for tr, va in splits.folds[seed]:
            if args.meta == "hgb":
                m = HistGradientBoostingRegressor(
                    learning_rate=0.03,
                    max_iter=200,
                    max_leaf_nodes=15,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=seed,
                )
            else:
                m = RidgeCV(alphas=np.logspace(-3, 3, 25))
            m.fit(X[tr], ly[tr])
            pred[va] = m.predict(X[va])
        s = score(pred, z["y"], ly)
        all_scores.append(s)
        print(f"seed {seed}: {s:.5f}")

    print(
        f"\n{args.tag} meta={args.meta} features={args.with_features}: "
        f"mean {np.mean(all_scores):.5f}  seeds={np.round(all_scores, 5)}"
    )


if __name__ == "__main__":
    main()
