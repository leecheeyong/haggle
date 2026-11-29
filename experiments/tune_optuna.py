"""Optuna tuning on inner folds only (never the scored outer fold).

For one outer training fold (seed 11, fold 0) we build K inner folds, precompute
the three feature views once, then let Optuna search hyperparameters. The
objective is RMSE in log1p space (identical ranking to RMSLE).

Best params are merged into experiments/zoo_params.json and the study is saved
to experiments/tuning_optuna_<model>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import zoo_models as Z

PIPE = Path(__file__).resolve().parent / "final_pipeline_utils.py"
PARAMS_PATH = C.EXPERIMENTS / "zoo_params.json"


def space(trial: optuna.Trial, name: str) -> dict:
    if name == "ExtraTrees":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 600, step=50),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
            max_features=trial.suggest_float("max_features", 0.3, 1.0),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 12),
        )
    if name == "RandomForest":
        depth = trial.suggest_categorical("max_depth", ["none", 10, 16, 24, 32])
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 600, step=50),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
            max_features=trial.suggest_float("max_features", 0.3, 0.9),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 12),
            max_depth=None if depth == "none" else int(depth),
        )
    if name in ("HistGB_Native", "HistGB_Deep"):
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
            max_iter=trial.suggest_int("max_iter", 250, 800, step=50),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 15, 63),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 8, 50),
            max_features=trial.suggest_float("max_features", 0.4, 1.0),
            l2_regularization=trial.suggest_float("l2_regularization", 0.0, 10.0),
        )
    if name == "KernelRidge":
        return dict(
            alpha=trial.suggest_float("alpha", 0.05, 5.0, log=True),
            gamma=trial.suggest_float("gamma", 0.0005, 0.02, log=True),
            n_quantiles=trial.suggest_categorical("n_quantiles", [100, 200, 300]),
        )
    if name == "SVR":
        return dict(
            C=trial.suggest_float("C", 0.05, 20.0, log=True),
            epsilon=trial.suggest_float("epsilon", 0.005, 0.3, log=True),
            gamma=trial.suggest_float("gamma", 0.0005, 0.02, log=True),
            n_quantiles=trial.suggest_categorical("n_quantiles", [100, 200, 300]),
        )
    if name == "KNN":
        return dict(
            n_neighbors=trial.suggest_int("n_neighbors", 5, 80),
            weights=trial.suggest_categorical("weights", ["distance", "uniform"]),
            p=trial.suggest_categorical("p", [1, 2]),
            n_quantiles=trial.suggest_categorical("n_quantiles", [100, 200, 300]),
        )
    if name == "Ridge":
        return dict(
            alpha=trial.suggest_float("alpha", 0.01, 100.0, log=True),
            n_quantiles=trial.suggest_categorical("n_quantiles", [100, 200, 300]),
        )
    if name == "MLP":
        hidden = trial.suggest_categorical(
            "hidden_layer_sizes", ["64", "128", "128,64", "256,128"]
        )
        return dict(
            hidden_layer_sizes=tuple(int(x) for x in hidden.split(",")),            alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            learning_rate_init=trial.suggest_float(
                "learning_rate_init", 1e-3, 1e-2, log=True
            ),
            n_quantiles=trial.suggest_categorical("n_quantiles", [100, 200]),
        )
    if name == "LGBM":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.0, 10.0),
            n_quantiles=trial.suggest_categorical("n_quantiles", [100, 200]),
        )
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--inner-folds", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    mod = C.load_module(PIPE, "tune_optuna_pipe")
    outer_tr, _ = splits.folds[11][0]
    train_df = df.iloc[splits.train_idx[outer_tr]].reset_index(drop=True)
    cols = C.raw_feature_cols(train_df, mod)
    y = np.log1p(train_df["hours_spent"].values)
    train_df = train_df[cols].reset_index(drop=True)

    kf = KFold(n_splits=3, shuffle=True, random_state=99)
    inner = list(kf.split(train_df))[: args.inner_folds]
    print(f"inner folds: {len(inner)} x ~{len(inner[0][1])} rows", flush=True)

    views = []
    for fi, (tr, va) in enumerate(inner):
        pipe = mod.DualViewPipeline(imp_threshold=0.0008)
        Xtr = pipe.fit_transform(train_df.iloc[tr].reset_index(drop=True), y[tr], seed=7 + fi)
        Xva = pipe.transform(train_df.iloc[va].reset_index(drop=True))
        views.append((Xtr, Xva, y[tr], y[va]))
    print("views ready", flush=True)

    for name in args.models.split(","):
        t0 = time.time()
        default = dict(Z.DEFAULTS[name])
        for k in ("early_stopping", "validation_fraction", "n_iter_no_change"):
            default.pop(k, None)
        if name == "MLP":
            default.pop("max_iter", None)
            default["hidden_layer_sizes"] = ",".join(
                str(x) for x in default["hidden_layer_sizes"]
            )
        if name == "RandomForest" and default.get("max_depth") is None:
            default["max_depth"] = "none"
        if name == "LGBM":
            default.pop("objective", None)
            default.pop("verbosity", None)

        def objective(trial: optuna.Trial, name=name):
            params = space(trial, name)
            scores = []
            for fi, (Xtr, Xva, ytr, yva) in enumerate(views):
                m = Z.build(name, params, seed=42 + fi, n_jobs=1)
                Z.fit_model(name, m, Xtr, ytr)
                pred = Z.predict_model(name, m, Xva)
                scores.append(float(np.sqrt(np.mean((pred - yva) ** 2))))
                trial.report(float(np.mean(scores)), fi)
                if fi + 1 < len(views) and trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(scores))

        sampler = optuna.samplers.TPESampler(seed=1234)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
        study = optuna.create_study(
            direction="minimize", sampler=sampler, pruner=pruner
        )
        study.enqueue_trial(default)
        study.optimize(
            objective,
            n_trials=args.trials,
            timeout=args.timeout,
            show_progress_bar=False,
        )

        trials = [
            {"number": t.number, "state": str(t.state), "value": t.value,
             "params": t.params}
            for t in study.trials
        ]
        out = {
            "model": name,
            "best_value": study.best_value,
            "best_params": study.best_params,
            "default_params": default,
            "n_trials": len(study.trials),
            "runtime_s": time.time() - t0,
            "trials": trials,
        }
        path = C.EXPERIMENTS / f"tuning_optuna_{name}.json"
        path.write_text(json.dumps(out, indent=2, default=str))

        merged = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
        merged[name] = study.best_params
        PARAMS_PATH.write_text(json.dumps(merged, indent=2, default=str))
        print(
            f"{name}: best {study.best_value:.5f} (default trial "
            f"{study.trials[0].value}) in {out['runtime_s']:.0f}s -> {study.best_params}",
            flush=True,
        )


if __name__ == "__main__":
    main()
