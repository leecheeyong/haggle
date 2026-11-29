"""One-shot 15% holdout evaluation: baseline vs final candidate(s).

Fits on the fixed 85% training split and scores the untouched 15% holdout.
Run only after all model decisions are frozen.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

BASELINE = Path("/tmp/opencode/ff450fc/pipeline_utils.py")
FINAL = Path(__file__).resolve().parent / "final_pipeline_utils.py"


def fit_predict_module(mod, train_df, test_df, seed=42, weights=None):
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
    if weights is None:
        weights = np.full(len(specs), 1.0 / len(specs))
    return preds, np.asarray(weights), [s[0] for s in specs]


def main():
    df = C.load_train()
    splits = C.build_splits(df)
    train_df = df.iloc[splits.train_idx].reset_index(drop=True)
    hold_df = df.iloc[splits.holdout_idx].reset_index(drop=True)
    y_hold = hold_df["hours_spent"].values
    print(f"train={len(train_df)} holdout={len(hold_df)}")

    # Baseline ff450fc: use its OOF-learned weights from the fixed CV (no holdout).
    base_mod = C.load_module(BASELINE, "holdout_baseline")
    z = np.load(C.EXPERIMENTS / "cache" / "baseline_ff450fc_seed11.npz", allow_pickle=True)
    base_w, _ = base_mod.learn_blend_weights(z["oof_log"], z["log_y"])
    b_preds, b_w, b_names = fit_predict_module(
        base_mod, train_df, hold_df, seed=42, weights=base_w
    )
    b_log = np.clip(b_preds @ b_w, np.log1p(y_hold).min(), np.log1p(y_hold).max())
    b_hours = np.clip(np.expm1(b_log), 0, base_mod.HOURS_CAP)
    b_score = C.rmsle(y_hold, b_hours)
    print(f"baseline ff450fc holdout RMSLE: {b_score:.5f}")
    print("  weights:", np.round(b_w, 3))

    # Final candidate: equal-weight 4 models, unseen-category fix.
    fin_mod = C.load_module(FINAL, "holdout_final")
    f_preds, f_w, f_names = fit_predict_module(fin_mod, train_df, hold_df, seed=42)
    f_log = np.clip(f_preds @ f_w, np.log1p(y_hold).min(), np.log1p(y_hold).max())
    f_hours = np.clip(np.expm1(f_log), 0, fin_mod.HOURS_CAP)
    f_score = C.rmsle(y_hold, f_hours)
    print(f"final candidate holdout RMSLE: {f_score:.5f}")
    print("  models:", f_names)

    # Paired bootstrap over holdout rows.
    rng = np.random.RandomState(20261129)
    n = len(y_hold)
    diffs = []
    b_scores = []
    f_scores = []
    for _ in range(5000):
        idx = rng.randint(0, n, n)
        bs = C.rmsle(y_hold[idx], b_hours[idx])
        fs = C.rmsle(y_hold[idx], f_hours[idx])
        b_scores.append(bs)
        f_scores.append(fs)
        diffs.append(fs - bs)
    diffs = np.asarray(diffs)
    print(
        "paired difference (final - baseline): "
        f"mean={diffs.mean():.5f}, 95% CI=[{np.quantile(diffs,.025):.5f}, "
        f"{np.quantile(diffs,.975):.5f}], P(final better)={np.mean(diffs < 0):.3f}"
    )
    print(
        f"baseline bootstrap 95% CI: [{np.quantile(b_scores,.025):.5f}, "
        f"{np.quantile(b_scores,.975):.5f}]"
    )
    print(
        f"final bootstrap 95% CI:    [{np.quantile(f_scores,.025):.5f}, "
        f"{np.quantile(f_scores,.975):.5f}]"
    )
    joblib.dump(
        {
            "y": y_hold,
            "baseline_hours": b_hours,
            "final_hours": f_hours,
            "baseline_score": b_score,
            "final_score": f_score,
            "paired_diff": diffs,
        },
        C.EXPERIMENTS / "holdout_results.joblib",
    )


if __name__ == "__main__":
    main()
