"""10-fold CV with exact-duplicate feature groups kept in the same fold."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

LAB = Path(__file__).resolve().parent / "pipeline_lab.py"


def main():
    df = C.load_train()
    splits = C.build_splits(df)
    mod = C.load_module(LAB, "dup_group")
    train_idx = splits.train_idx
    train_df = df.iloc[train_idx].reset_index(drop=True)
    cols = C.raw_feature_cols(train_df, mod)
    X = train_df[cols].fillna("__nan__").astype(str)
    key = X.agg("|".join, axis=1)
    groups = pd.factorize(key)[0]
    y_bins = splits.bins[train_idx]

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=11)
    folds = [(tr.astype(int), va.astype(int)) for tr, va in sgkf.split(X, y_bins, groups)]
    sp = C.Splits(splits.holdout_idx, train_idx, {1: folds}, splits.bins)
    res = C.run_cv(mod, df, sp, 1)
    ev = C.evaluate_oof(
        res["oof_log"], res["y"], res["log_y"], folds, mod.learn_blend_weights,
        HOURS_CAP=mod.HOURS_CAP,
    )
    print(f"duplicate-grouped 10-fold RMSLE: {ev['blend_rmsle']:.5f}")
    print("random 10-fold seed 11 eq4: 0.65350")
    C.append_experiment(
        dict(
            exp_id="eq4_duplicate_grouped_cv",
            tag="eq4_unseenfix",
            change="keep exact duplicate feature rows in the same fold",
            cv_seed="11",
            mean_blend_rmsle=ev["blend_rmsle"],
            seed_11=ev["blend_rmsle"], seed_22="", seed_33="",
            delta_vs_baseline="",
            runtime_s=res["runtime_s"],
            model_size_mb="",
            accepted="diagnostic",
            notes="StratifiedGroupKFold on exact duplicate key; compare 0.65350",
        )
    )


if __name__ == "__main__":
    main()
