import time
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import root_mean_squared_log_error, mean_absolute_error

from pipeline_utils import (
    DualViewPipeline,
    get_fold_models,
    EXCLUDED_COLS,
    HOURS_CAP,
)

t0 = time.time()
df = pd.read_csv("train.csv")
y = df["hours_spent"].values
log_y = np.log1p(y)

raw_cols = [
    c
    for c in df.columns
    if c not in EXCLUDED_COLS and not c.endswith("_hours") and not c.endswith("_bucket")
]
train_sub = df[raw_cols].copy()

N_SPLITS = 10
SEED = 1
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

model_names = [n for n, _, _ in get_fold_models(1)]
n_models = len(model_names)
oof_log = np.zeros((len(train_sub), n_models))

print(
    f"Running {N_SPLITS}-Fold CV on {len(train_sub)} training rows "
    f"across {n_models} models..."
)

for fold, (tr_idx, va_idx) in enumerate(kf.split(train_sub)):
    tr_df = train_sub.iloc[tr_idx].reset_index(drop=True)
    va_df = train_sub.iloc[va_idx].reset_index(drop=True)
    y_tr = log_y[tr_idx]

    pipe = DualViewPipeline(imp_threshold=0.0008)
    Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(tr_df, y_tr, seed=42 + fold)
    Xva_tree, Xva_hgb, Xva_qt = pipe.transform(va_df)

    for m_idx, (name, view_type, model) in enumerate(get_fold_models(42 + fold)):
        if view_type == "tree":
            model.fit(Xtr_tree.to_numpy(), y_tr)
            oof_log[va_idx, m_idx] = model.predict(Xva_tree.to_numpy())
        elif view_type == "hgb":
            model.fit(Xtr_hgb, y_tr)
            oof_log[va_idx, m_idx] = model.predict(Xva_hgb)
        else:
            model.fit(Xtr_qt.to_numpy(), y_tr)
            oof_log[va_idx, m_idx] = model.predict(Xva_qt.to_numpy())

    print(f"  Completed fold {fold + 1}/{N_SPLITS} ({time.time() - t0:.1f}s)")

print("\n--- Individual 10-Fold OOF Scores ---")
for m_idx, name in enumerate(model_names):
    p = np.expm1(np.clip(oof_log[:, m_idx], log_y.min(), log_y.max())).clip(
        0, HOURS_CAP
    )
    print(f"10-Fold OOF {name:<16} -> RMSLE: {root_mean_squared_log_error(y, p):.5f}")

# Equal weights
weights = np.full(n_models, 1.0 / n_models)

print("\n--- Equal Blend Weights ---")
for name, w in zip(model_names, weights):
    print(f"  {name:<16}: {w:.4f}")

# Evaluate on full OOF
blended_pred = np.clip(oof_log @ weights, log_y.min(), log_y.max())
blended_hours = np.expm1(blended_pred).clip(0, HOURS_CAP)
oof_rmsle = root_mean_squared_log_error(y, blended_hours)
print(f"\n10-Fold OOF Blended RMSLE: {oof_rmsle:.5f}")

# Random holdout for comparison
tr_df2, ho_df2, y_tr2, y_ho2 = train_test_split(train_sub, y, test_size=0.2, random_state=SEED)
log_y_tr2 = np.log1p(y_tr2)
log_y_ho2 = np.log1p(y_ho2)

pipe_ho2 = DualViewPipeline(imp_threshold=0.0008)
Xtr_tree2, Xtr_hgb2, Xtr_qt2 = pipe_ho2.fit_transform(tr_df2, log_y_tr2, seed=1)
Xho_tree2, Xho_hgb2, Xho_qt2 = pipe_ho2.transform(ho_df2)

fold_preds2 = np.zeros((len(ho_df2), n_models))
for m_idx, (name, view_type, model) in enumerate(get_fold_models(1)):
    if view_type == "tree":
        model.fit(Xtr_tree2.to_numpy(), log_y_tr2)
        fold_preds2[:, m_idx] = model.predict(Xho_tree2.to_numpy())
    elif view_type == "hgb":
        model.fit(Xtr_hgb2, log_y_tr2)
        fold_preds2[:, m_idx] = model.predict(Xho_hgb2)
    else:
        model.fit(Xtr_qt2.to_numpy(), log_y_tr2)
        fold_preds2[:, m_idx] = model.predict(Xho_qt2.to_numpy())

holdout_blend2 = np.clip(fold_preds2 @ weights, log_y_ho2.min(), log_y_ho2.max())
holdout_hours2 = np.expm1(holdout_blend2).clip(0, HOURS_CAP)
ho_rmsle2 = root_mean_squared_log_error(y_ho2, holdout_hours2)
ho_mae2 = mean_absolute_error(y_ho2, holdout_hours2)
print(f"Random Holdout RMSLE: {ho_rmsle2:.5f} | MAE: {ho_mae2:.2f}")

print(f"Finished CV in {time.time() - t0:.1f} seconds!")

# Bagged retrain on 100% of train.csv
print("\nRetraining bagged models on 100% of train.csv for saved bundle...")
pipe = DualViewPipeline(imp_threshold=0.0008)
Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(train_sub, log_y, seed=1)

BAG_SEEDS = (101, 202, 303, 404, 505)
ET_SEEDS = (101, 202)

# Match compare pipeline bagging more closely - stay under 30 MB
BAG_COUNTS = {
    "ExtraTrees": 1,
    "HistGB_Native": 2,
    "HistGB_Deep": 2,
    "KernelRidge": 1,
    "XGB": 2,
}

trained = {}
for m_idx, (name, view_type, _) in enumerate(get_fold_models(SEED)):
    n_bags = BAG_COUNTS.get(name, 1)
    if name == "ExtraTrees":
        bag_seeds = ET_SEEDS[:n_bags]
    else:
        bag_seeds = BAG_SEEDS[:n_bags]

    model_list = []
    if name == "ExtraTrees":
        for s in bag_seeds:
            m = ExtraTreesRegressor(
                n_estimators=160,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
                random_state=s,
            )
            m.fit(Xtr_tree.to_numpy(), log_y)
            model_list.append(("tree", m))
    elif view_type == "tree":
        for s in bag_seeds:
            m = get_fold_models(s)[m_idx][2]
            m.fit(Xtr_tree.to_numpy(), log_y)
            model_list.append(("tree", m))
    elif view_type == "hgb":
        for s in bag_seeds:
            if name == "XGB":
                from xgboost import XGBRegressor
                m = XGBRegressor(
                    n_estimators=700,
                    learning_rate=0.03,
                    max_depth=6,
                    min_child_weight=5,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_lambda=2.0,
                    tree_method="hist",
                    enable_categorical=True,
                    n_jobs=2,
                    random_state=s,
                )
            else:
                m = get_fold_models(s)[m_idx][2]
            m.fit(Xtr_hgb, log_y)
            model_list.append(("hgb", m))
    else:
        for s in bag_seeds:
            m = get_fold_models(s)[m_idx][2]
            m.fit(Xtr_qt.to_numpy(), log_y)
            model_list.append(("qt", m))

    trained[name] = model_list
    print(f"  {name:<16} -> {len(model_list)} bagged models (weight={weights[m_idx]:.4f})")

bundle = {
    "trained": trained,
    "pipe": pipe,
    "weights": weights,
    "model_names": model_names,
    "raw_cols": raw_cols,
    "log_y_min": float(log_y.min()),
    "log_y_max": float(log_y.max()),
    "hours_min": float(y.min()),
}
joblib.dump(bundle, "model_bundle.joblib", compress=3, protocol=4)

size_mb = os.path.getsize("model_bundle.joblib") / 1e6
print(f"Saved model_bundle.joblib ({size_mb:.1f} MB)")