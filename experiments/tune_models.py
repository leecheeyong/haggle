"""Limited randomized tuning inside training folds (no outer-validation tuning).

For one outer training fold, run 3-fold inner CV over random parameter sets.
The outer validation fold is never used here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

LAB = Path(__file__).resolve().parent / "pipeline_lab.py"


def sample_params(kind, rng):
    if kind == "lgbm":
        return dict(
            n_estimators=int(rng.choice([300, 500, 700, 900])),
            learning_rate=float(rng.choice([0.02, 0.03, 0.05])),
            num_leaves=int(rng.choice([15, 31, 47, 63])),
            min_child_samples=int(rng.choice([10, 20, 40])),
            subsample=float(rng.choice([0.7, 0.85, 1.0])),
            colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
            reg_lambda=float(rng.choice([0.0, 1.0, 5.0, 10.0])),
        )
    if kind == "xgb":
        return dict(
            n_estimators=int(rng.choice([300, 500, 700])),
            learning_rate=float(rng.choice([0.02, 0.03, 0.05])),
            max_depth=int(rng.choice([4, 5, 6, 7])),
            min_child_weight=float(rng.choice([1.0, 3.0, 5.0])),
            subsample=float(rng.choice([0.7, 0.85, 1.0])),
            colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
            reg_lambda=float(rng.choice([0.5, 2.0, 5.0])),
        )
    if kind == "catboost":
        return dict(
            iterations=int(rng.choice([500, 700, 900])),
            learning_rate=float(rng.choice([0.025, 0.035, 0.05])),
            depth=int(rng.choice([4, 5, 6, 7])),
            l2_leaf_reg=float(rng.choice([3.0, 5.0, 7.0])),
            rsm=float(rng.choice([0.7, 0.85, 1.0])),
        )
    raise ValueError(kind)


def make_model(kind, params, seed):
    import pipeline_lab as lab

    spec = {"type": kind, "name": kind, "params": params}
    made = lab._extra_spec(spec, seed)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lgbm", "xgb", "catboost"])
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--outer-fold", type=int, default=0)
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    outer_tr, _ = splits.folds[11][args.outer_fold]
    train_idx = splits.train_idx[outer_tr]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    y = np.log1p(train_df["hours_spent"].values)
    _mod = C.load_module(LAB, f"tune_cols_{args.model}")
    cols = C.raw_feature_cols(train_df, _mod)
    train_df = train_df[cols].reset_index(drop=True)

    rng = np.random.RandomState(123 + args.outer_fold)
    configs = [{}]  # default
    seen = {json.dumps({}, sort_keys=True)}
    while len(configs) < args.trials:
        p = sample_params(args.model, rng)
        key = json.dumps(p, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(p)

    inner = KFold(n_splits=3, shuffle=True, random_state=99)
    fold_views = []
    for tr, va in inner.split(train_df):
        mod = C.load_module(LAB, f"tune_{args.model}")
        pipe = mod.DualViewPipeline(imp_threshold=0.0008)
        Xtr = pipe.fit_transform(train_df.iloc[tr].reset_index(drop=True), y[tr], seed=7)
        Xva = pipe.transform(train_df.iloc[va].reset_index(drop=True))
        fold_views.append((Xtr, Xva, y[tr], y[va]))

    results = []
    for ci, params in enumerate(configs):
        scores = []
        for fi, (Xtr, Xva, ytr, yva) in enumerate(fold_views):
            made = make_model(args.model, params, 42 + fi)
            if made is None:
                continue
            name, view_type, model = made
            if view_type == "qt":
                model.fit(Xtr[2].to_numpy(), ytr)
                pred = model.predict(Xva[2].to_numpy())
            elif view_type == "hgb":
                model.fit(Xtr[1], ytr)
                pred = model.predict(Xva[1])
            else:
                model.fit(Xtr[1], ytr, cat_features=["primary_language", "framework", "hosting_type", "project_category"], verbose=False)
                pred = model.predict(Xva[1])
            scores.append(float(np.sqrt(np.mean((pred - yva) ** 2))))
        results.append((float(np.mean(scores)), params))
        print(f"trial {ci + 1}/{len(configs)} rmse_log={np.mean(scores):.5f} {params}", flush=True)

    results.sort(key=lambda x: x[0])
    best_score, best_params = results[0]
    out = {
        "model": args.model,
        "outer_fold": args.outer_fold,
        "best_inner_rmse_log": best_score,
        "best_params": best_params,
        "trials": [{"score": s, "params": p} for s, p in results],
    }
    path = C.EXPERIMENTS / f"tuning_{args.model}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nBEST {args.model}: {best_score:.5f} {best_params}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
