import time
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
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

# Equal weights (more robust than SLSQP)
weights = np.full(n_models, 1.0 / n_models)
blended_pred = np.clip(oof_log @ weights, log_y.min(), log_y.max())
blended_hours = np.expm1(blended_pred).clip(0, HOURS_CAP)
oof_rmsle = root_mean_squared_log_error(y, blended_hours)

print("\n--- Equal Blend Weights ---")
for name, w in zip(model_names, weights):
    print(f"  {name:<16}: {w:.4f}")
print(f"\n10-Fold OOF Blended RMSLE: {oof_rmsle:.5f}")
print(f"Finished CV in {time.time() - t0:.1f} seconds!")

# Holdout sanity check
from sklearn.model_selection import train_test_split

holdout_df, val_df, holdout_y, val_y = train_test_split(
    train_sub, y, test_size=0.2, random_state=SEED
)
holdout_log_y = np.log1p(holdout_y)
pipe_ho = DualViewPipeline(imp_threshold=0.0008)
Xtr_tree, Xtr_hgb, Xtr_qt = pipe_ho.fit_transform(holdout_df, holdout_log_y, seed=1)
Xva_tree, Xva_hgb, Xva_qt = pipe_ho.transform(val_df)

fold_preds = np.zeros((len(val_df), n_models))
for m_idx, (name, view_type, model) in enumerate(get_fold_models(1)):
    if view_type == "tree":
        model.fit(Xtr_tree.to_numpy(), holdout_log_y)
        fold_preds[:, m_idx] = model.predict(Xva_tree.to_numpy())
    elif view_type == "hgb":
        model.fit(Xtr_hgb, holdout_log_y)
        fold_preds[:, m_idx] = model.predict(Xva_hgb)
    else:
        model.fit(Xtr_qt.to_numpy(), holdout_log_y)
        fold_preds[:, m_idx] = model.predict(Xva_qt.to_numpy())

holdout_blend = np.clip(fold_preds @ weights, holdout_log_y.min(), holdout_log_y.max())
holdout_pred = np.expm1(holdout_blend).clip(0, HOURS_CAP)
holdout_rmsle = root_mean_squared_log_error(val_y, holdout_pred)
holdout_mae = mean_absolute_error(val_y, holdout_pred)
print(f"Holdout (random_state=1) RMSLE: {holdout_rmsle:.5f} | MAE: {holdout_mae:.2f}")

# Bagged retrain on 100% of train.csv
print("\nRetraining bagged models on 100% of train.csv for saved bundle...")
pipe = DualViewPipeline(imp_threshold=0.0008)
Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(train_sub, log_y, seed=1)

BAG_SEEDS = (101, 202, 303, 404, 505)
ET_SEEDS = (101, 202)

# Custom bag counts to keep bundle < 30 MB
BAG_COUNTS = {
    "ExtraTrees": 1,
    "HistGB_Native": 2,
    "HistGB_Deep": 1,
    "KernelRidge": 1,
}

trained = {}
for m_idx, (name, view_type, _) in enumerate(get_fold_models(SEED)):
    n_bags = BAG_COUNTS.get(name, 1)
    bag_seeds = BAG_SEEDS[:n_bags]
    if name == "ExtraTrees":
        bag_seeds = ET_SEEDS[:n_bags]

    model_list = []
    if name == "ExtraTrees":
        for s in bag_seeds:
            m = ExtraTreesRegressor(
                n_estimators=250,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
                random_state=s,
            )
            m.fit(Xtr_tree.to_numpy(), log_y)
            model_list.append(("tree", m))
    else:
        for b_seed in bag_seeds:
            m = get_fold_models(b_seed)[m_idx][2]
            if view_type == "tree":
                m.fit(Xtr_tree.to_numpy(), log_y)
                model_list.append(("tree", m))
            elif view_type == "hgb":
                m.fit(Xtr_hgb, log_y)
                model_list.append(("hgb", m))
            else:
                m.fit(Xtr_qt.to_numpy(), log_y)
                model_list.append(("qt", m))

    trained[name] = model_list
    print(f"  {name:<16} -> {len(model_list)} bagged models")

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
joblib.dump(bundle, "model_bundle.joblib", compress=4, protocol=4)

size_mb = os.path.getsize("model_bundle.joblib") / 1e6
print(f"Saved model_bundle.joblib ({size_mb:.1f} MB)")