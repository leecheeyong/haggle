"""Screen sample weighting toward larger projects (seed 11 by default).

RMSLE is dominated by the 30h+ tail, so upweighting those rows may help even
though the metric itself is unweighted. Weights are applied inside each fold.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

PIPE = Path(__file__).resolve().parent / "final_pipeline_utils.py"


def fit_weighted(name, view_type, model, views, y, w):
    X_tree, X_hgb, X_qt = views
    if view_type == "tree":
        model.fit(X_tree.to_numpy(), y, sample_weight=w)
    elif view_type == "hgb":
        model.fit(X_hgb, y, sample_weight=w)
    elif view_type == "cboost":
        model.fit(X_hgb, y, cat_features=C.CAT_COLS, sample_weight=w, verbose=False)
    else:
        model.fit(X_qt.to_numpy(), y, kernelridge__sample_weight=w)


def predict(name, view_type, model, views):
    X_tree, X_hgb, X_qt = views
    if view_type == "tree":
        return model.predict(X_tree.to_numpy())
    if view_type == "hgb":
        return model.predict(X_hgb)
    return model.predict(X_qt.to_numpy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0,1,2,3")
    ap.add_argument("--threshold", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    mod = C.load_module(PIPE, "weight_test")
    train_df = df.iloc[splits.train_idx].reset_index(drop=True)
    cols = C.raw_feature_cols(train_df, mod)
    train_df = train_df[cols].copy()
    y = df["hours_spent"].values[splits.train_idx]
    log_y = np.log1p(y)
    folds = splits.folds[args.seed]

    for alpha in [float(a) for a in args.alphas.split(",")]:
        oof = np.zeros((len(train_df), 4))
        for fold, (tr, va) in enumerate(folds):
            tr_df = train_df.iloc[tr].reset_index(drop=True)
            va_df = train_df.iloc[va].reset_index(drop=True)
            pipe = mod.DualViewPipeline(imp_threshold=0.0008)
            views_tr = pipe.fit_transform(tr_df, log_y[tr], seed=42 + fold)
            views_va = pipe.transform(va_df)
            w = 1.0 + alpha * (y[tr] >= args.threshold).astype(float)
            for j, (name, vt, model) in enumerate(mod.get_fold_models(42 + fold)):
                fit_weighted(name, vt, model, views_tr, log_y[tr], w)
                oof[va, j] = predict(name, vt, model, views_va)
        pred = np.clip(
            np.expm1(np.clip(oof.mean(1), log_y.min(), log_y.max())), 0, 140.7
        )
        print(
            f"alpha={alpha:<4} seed {args.seed}: {C.rmsle(y, pred):.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
