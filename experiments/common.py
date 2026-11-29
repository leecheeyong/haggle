"""Shared evaluation utilities for the hours_spent experiments.

Rules enforced here:
- A fixed 15% holdout is created once and never used for decisions.
- The remaining 85% is split with StratifiedKFold seeds 11, 22, 33.
- Blend weights are cross-fitted: for each validation fold, weights are learned
  only on the other folds' OOF rows.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
HOLDOUT_SEED = 20261129
HOLDOUT_FRAC = 0.15
CV_SEEDS = (11, 22, 33)
N_SPLITS = 10
BIN_Q = 20


def rmsle(y_true, y_pred):
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    return float(
        np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))
    )


def load_train():
    df = pd.read_csv(ROOT / "train.csv")
    return df


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Splits:
    holdout_idx: np.ndarray
    train_idx: np.ndarray
    folds: dict
    bins: np.ndarray
    meta: dict = field(default_factory=dict)


def build_splits(df, cache_path=None, force=False):
    cache_path = Path(cache_path or EXPERIMENTS / "fixed_splits.joblib")
    if cache_path.exists() and not force:
        obj = joblib.load(cache_path)
        return Splits(**obj)

    log_y = np.log1p(df["hours_spent"].values)
    bins = pd.qcut(log_y, q=BIN_Q, labels=False, duplicates="drop").astype(int)
    all_idx = np.arange(len(df))
    train_idx, holdout_idx = train_test_split(
        all_idx,
        test_size=HOLDOUT_FRAC,
        random_state=HOLDOUT_SEED,
        stratify=bins,
    )
    train_idx = np.sort(train_idx)
    holdout_idx = np.sort(holdout_idx)
    train_bins = bins[train_idx]

    folds = {}
    for seed in CV_SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        folds[seed] = [
            (tr.astype(int), va.astype(int))
            for tr, va in skf.split(np.zeros(len(train_idx)), train_bins)
        ]

    obj = dict(
        holdout_idx=holdout_idx,
        train_idx=train_idx,
        folds=folds,
        bins=bins,
        meta={
            "holdout_seed": HOLDOUT_SEED,
            "holdout_frac": HOLDOUT_FRAC,
            "cv_seeds": list(CV_SEEDS),
            "n_splits": N_SPLITS,
            "bin_q": BIN_Q,
            "n_total": int(len(df)),
            "n_train": int(len(train_idx)),
            "n_holdout": int(len(holdout_idx)),
        },
    )
    joblib.dump(obj, cache_path, compress=3)
    return Splits(**obj)


def raw_feature_cols(df, mod):
    return [
        c
        for c in df.columns
        if c not in mod.EXCLUDED_COLS
        and not c.endswith("_hours")
        and not c.endswith("_bucket")
    ]


def _fit_predict_fold(mod, tr_df, va_df, y_tr, seed_base, fold, model_filter=None):
    pipe = mod.DualViewPipeline(imp_threshold=0.0008)
    Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(tr_df, y_tr, seed=seed_base + fold)
    Xva_tree, Xva_hgb, Xva_qt = pipe.transform(va_df)

    specs = mod.get_fold_models(seed_base + fold)
    if model_filter is not None:
        specs = [s for s in specs if s[0] in model_filter]

    names = [s[0] for s in specs]
    preds = np.zeros((len(va_df), len(specs)))
    for m_idx, (name, view_type, model) in enumerate(specs):
        if view_type == "tree":
            model.fit(Xtr_tree.to_numpy(), y_tr)
            preds[:, m_idx] = model.predict(Xva_tree.to_numpy())
        elif view_type == "hgb":
            model.fit(Xtr_hgb, y_tr)
            preds[:, m_idx] = model.predict(Xva_hgb)
        elif view_type == "cboost":
            model.fit(Xtr_hgb, y_tr, cat_features=mod.CAT_COLS, verbose=False)
            preds[:, m_idx] = model.predict(Xva_hgb)
        else:
            model.fit(Xtr_qt.to_numpy(), y_tr)
            preds[:, m_idx] = model.predict(Xva_qt.to_numpy())
    return preds, names


def run_cv(
    mod,
    df,
    splits,
    seed,
    seed_base=42,
    model_filter=None,
    verbose=True,
):
    """Run 10-fold CV on the fixed 85% training split for one CV seed.

    Returns dict with oof_log (n_train x n_models), model_names, runtime.
    """
    t0 = time.time()
    train_idx = splits.train_idx
    train_sub = df.iloc[train_idx].reset_index(drop=True)
    cols = raw_feature_cols(train_sub, mod)
    train_sub = train_sub[cols].copy()
    y = df["hours_spent"].values[train_idx]
    log_y = np.log1p(y)

    folds = splits.folds[seed]
    oof_log = None
    model_names = None
    for fold, (tr_rel, va_rel) in enumerate(folds):
        tr_df = train_sub.iloc[tr_rel].reset_index(drop=True)
        va_df = train_sub.iloc[va_rel].reset_index(drop=True)
        preds, names = _fit_predict_fold(
            mod, tr_df, va_df, log_y[tr_rel], seed_base, fold, model_filter
        )
        if oof_log is None:
            model_names = names
            oof_log = np.zeros((len(train_sub), len(names)))
        oof_log[va_rel, :] = preds
        if verbose:
            print(
                f"    seed {seed} fold {fold + 1}/{len(folds)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    return {
        "oof_log": oof_log,
        "model_names": model_names,
        "y": y,
        "log_y": log_y,
        "runtime_s": time.time() - t0,
    }


def cross_fitted_blend(oof_log, log_y, folds, learn_fn):
    """Fit blend weights on the other folds, score each fold out-of-sample."""
    pred = np.zeros(len(log_y))
    weights = []
    for tr_rel, va_rel in folds:
        w, _ = learn_fn(oof_log[tr_rel], log_y[tr_rel])
        weights.append(w)
        pred[va_rel] = oof_log[va_rel] @ w
    return pred, np.asarray(weights)


def evaluate_oof(
    oof_log,
    y,
    log_y,
    folds,
    learn_fn,
    HOURS_CAP=140.7,
    log_min=None,
    log_max=None,
):
    """Return honest cross-fitted blend score and per-model scores."""
    if log_min is None:
        log_min = float(np.min(log_y))
    if log_max is None:
        log_max = float(np.max(log_y))
    blend_log, weights = cross_fitted_blend(oof_log, log_y, folds, learn_fn)
    blend_log = np.clip(blend_log, log_min, log_max)
    blend_pred = np.clip(np.expm1(blend_log), 0.0, HOURS_CAP)
    per_model = {}
    for i in range(oof_log.shape[1]):
        p = np.clip(np.expm1(np.clip(oof_log[:, i], log_min, log_max)), 0.0, HOURS_CAP)
        per_model[i] = rmsle(y, p)
    return {
        "blend_rmsle": rmsle(y, blend_pred),
        "blend_log": blend_log,
        "blend_pred": blend_pred,
        "weights": weights,
        "per_model": per_model,
    }


def append_experiment(row, path=None):
    path = Path(path or EXPERIMENTS / "experiments.csv")
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def package_versions():
    import importlib.metadata as md

    out = {}
    for p in [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "joblib",
        "catboost",
        "xgboost",
        "lightgbm",
        "matplotlib",
        "optuna",
    ]:
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    return out


def json_dumps(obj):
    return json.dumps(obj, default=str, sort_keys=True)
