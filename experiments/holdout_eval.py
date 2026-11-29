"""Second-look 15% holdout evaluation for a new candidate.

The holdout was already used once for the eq4-vs-baseline comparison, so this
result is informational only: it must not drive model selection. The script
fits on the fixed 85% split and reports a paired bootstrap against the stored
eq4 holdout predictions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

CACHE = C.EXPERIMENTS / "cache"


def fit_predict(mod, train_df, test_df, seed=42):
    y = np.log1p(train_df["hours_spent"].values)
    cols = C.raw_feature_cols(train_df, mod)
    train_sub = train_df[cols].copy()
    test_sub = test_df.reindex(columns=cols).copy()
    pipe = mod.DualViewPipeline(imp_threshold=0.0008)
    Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(train_sub, y, seed=seed)
    Xte_tree, Xte_hgb, Xte_qt = pipe.transform(test_sub)
    specs = mod.get_fold_models(seed)
    preds = np.zeros((len(test_df), len(specs)))
    for i, (name, view_type, model) in enumerate(specs):
        if view_type == "tree":
            model.fit(Xtr_tree.to_numpy(), y)
            preds[:, i] = model.predict(Xte_tree.to_numpy())
        elif view_type == "hgb":
            model.fit(Xtr_hgb, y)
            preds[:, i] = model.predict(Xte_hgb)
        elif view_type == "cboost":
            model.fit(Xtr_hgb, y, cat_features=mod.CAT_COLS, verbose=False)
            preds[:, i] = model.predict(Xte_hgb)
        else:
            model.fit(Xtr_qt.to_numpy(), y)
            preds[:, i] = model.predict(Xte_qt.to_numpy())
    w = np.full(len(specs), 1.0 / len(specs))
    return preds, w, [s[0] for s in specs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--tag", default="candidate2")
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    train_df = df.iloc[splits.train_idx].reset_index(drop=True)
    hold_df = df.iloc[splits.holdout_idx].reset_index(drop=True)
    y = hold_df["hours_spent"].values

    mod = C.load_module(args.module, args.tag)
    preds, w, names = fit_predict(mod, train_df, hold_df)
    pred_log = np.clip(preds @ w, np.log1p(y).min(), np.log1p(y).max())
    hours = np.clip(np.expm1(pred_log), 0, mod.HOURS_CAP)
    score = C.rmsle(y, hours)
    print(f"{args.tag}: holdout RMSLE {score:.5f}  models={names}")

    stored = C.EXPERIMENTS / "holdout_results.joblib"
    if stored.exists():
        old = joblib.load(stored)
        eq4 = old["final_hours"]
        print(f"eq4 (first look): {old['final_score']:.5f}")
        rng = np.random.RandomState(20261129)
        n = len(y)
        diffs = []
        for _ in range(5000):
            i = rng.randint(0, n, n)
            diffs.append(C.rmsle(y[i], hours[i]) - C.rmsle(y[i], eq4[i]))
        diffs = np.asarray(diffs)
        print(
            f"paired diff (new - eq4): {diffs.mean():+.5f} "
            f"95% CI [{np.quantile(diffs, .025):+.5f}, {np.quantile(diffs, .975):+.5f}] "
            f"P(new better)={np.mean(diffs < 0):.3f}"
        )
    np.savez_compressed(
        CACHE / f"holdout_{args.tag}.npz", y=y, hours=hours, names=np.array(names)
    )


if __name__ == "__main__":
    main()
