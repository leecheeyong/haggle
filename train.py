import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from pipeline_utils import (
    CAT_COLS,
    EXCLUDED_COLS,
    HOURS_CAP,
    DualViewPipeline,
    get_fold_models,
    learn_blend_weights,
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

# ---------- 10-Fold CV OOF for blend weights ----------
N_SPLITS = 10
SEED = 1
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

model_names = [n for n, _, _ in get_fold_models(SEED)]
n_models = len(model_names)
oof_log = np.zeros((len(train_sub), n_models))

print(
    f"Running {N_SPLITS}-Fold CV on {len(train_sub)} training rows "
    f"across {n_models} requirements.txt-native models..."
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
        elif view_type == "hgb_poisson":
            model.fit(Xtr_hgb, np.expm1(y_tr))
            oof_log[va_idx, m_idx] = np.log1p(np.clip(model.predict(Xva_hgb), 0, None))
        elif view_type == "cboost":
            model.fit(Xtr_hgb, y_tr, cat_features=CAT_COLS, verbose=False)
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

weights, _ = learn_blend_weights(oof_log, log_y)
blended_pred = np.clip(oof_log @ weights, log_y.min(), log_y.max())
blended_hours = np.expm1(blended_pred).clip(0, HOURS_CAP)
oof_rmsle = root_mean_squared_log_error(y, blended_hours)

print("\n--- Learned Shift-Resilient Blend Weights ---")
for name, w in zip(model_names, weights):
    print(f"  {name:<16}: {w:.4f}")
print(f"\n10-Fold OOF Blended RMSLE: {oof_rmsle:.5f}")
print(f"Finished CV in {time.time() - t0:.1f} seconds!")

# ---------- Unseen-Framework GroupKFold Check (Simulates Live Cohort Shift!) ----------
if "framework" in train_sub.columns:
    gkf = GroupKFold(n_splits=5)
    grp_labels = train_sub["framework"].fillna("missing").astype(str)
    g_oof = np.zeros((len(train_sub), n_models))
    for g_fold, (gtr_i, gva_i) in enumerate(gkf.split(train_sub, log_y, groups=grp_labels)):
        g_pipe = DualViewPipeline(imp_threshold=0.0008)
        Xt_tr, Xh_tr, Xq_tr = g_pipe.fit_transform(
            train_sub.iloc[gtr_i].reset_index(drop=True), log_y[gtr_i], seed=10 + g_fold
        )
        Xt_va, Xh_va, Xq_va = g_pipe.transform(
            train_sub.iloc[gva_i].reset_index(drop=True)
        )
        for m_idx, (name, view_type, model) in enumerate(get_fold_models(10 + g_fold)):
            if weights[m_idx] < 1e-6:
                continue
            if view_type == "tree":
                model.fit(Xt_tr.to_numpy(), log_y[gtr_i])
                g_oof[gva_i, m_idx] = model.predict(Xt_va.to_numpy())
            elif view_type == "hgb":
                model.fit(Xh_tr, log_y[gtr_i])
                g_oof[gva_i, m_idx] = model.predict(Xh_va)
            elif view_type == "hgb_poisson":
                model.fit(Xh_tr, np.expm1(log_y[gtr_i]))
                g_oof[gva_i, m_idx] = np.log1p(np.clip(model.predict(Xh_va), 0, None))
            elif view_type == "cboost":
                model.fit(Xh_tr, log_y[gtr_i], cat_features=CAT_COLS, verbose=False)
                g_oof[gva_i, m_idx] = model.predict(Xh_va)
            else:
                model.fit(Xq_tr.to_numpy(), log_y[gtr_i])
                g_oof[gva_i, m_idx] = model.predict(Xq_va.to_numpy())
    g_pred = np.expm1(np.clip(g_oof @ weights, log_y.min(), log_y.max())).clip(0, HOURS_CAP)
    print(f"Unseen-Framework 5-Fold Shift RMSLE: {root_mean_squared_log_error(y, g_pred):.5f}")

# ---------- Holdout sanity check (random_state=1) ----------
holdout_df, val_df, holdout_y, val_y = train_test_split(
    train_sub, y, test_size=0.2, random_state=SEED
)
holdout_log_y = np.log1p(holdout_y)
pipe_ho = DualViewPipeline(imp_threshold=0.0008)
Xtr_tree, Xtr_hgb, Xtr_qt = pipe_ho.fit_transform(holdout_df, holdout_log_y, seed=SEED)
Xva_tree, Xva_hgb, Xva_qt = pipe_ho.transform(val_df)

fold_preds = np.zeros((len(val_df), n_models))
for m_idx, (name, view_type, model) in enumerate(get_fold_models(SEED)):
    if weights[m_idx] < 1e-6:
        continue
    if view_type == "tree":
        model.fit(Xtr_tree.to_numpy(), holdout_log_y)
        fold_preds[:, m_idx] = model.predict(Xva_tree.to_numpy())
    elif view_type == "hgb":
        model.fit(Xtr_hgb, holdout_log_y)
        fold_preds[:, m_idx] = model.predict(Xva_hgb)
    elif view_type == "hgb_poisson":
        model.fit(Xtr_hgb, np.expm1(holdout_log_y))
        fold_preds[:, m_idx] = np.log1p(np.clip(model.predict(Xva_hgb), 0, None))
    elif view_type == "cboost":
        model.fit(Xtr_hgb, holdout_log_y, cat_features=CAT_COLS, verbose=False)
        fold_preds[:, m_idx] = model.predict(Xva_hgb)
    else:
        model.fit(Xtr_qt.to_numpy(), holdout_log_y)
        fold_preds[:, m_idx] = model.predict(Xva_qt.to_numpy())

holdout_blend = np.clip(fold_preds @ weights, holdout_log_y.min(), holdout_log_y.max())
holdout_pred = np.expm1(holdout_blend).clip(0, HOURS_CAP)
holdout_rmsle = root_mean_squared_log_error(val_y, holdout_pred)
holdout_mae = mean_absolute_error(val_y, holdout_pred)
print(f"Holdout (random_state=1) RMSLE: {holdout_rmsle:.5f} | MAE: {holdout_mae:.2f}")

# ---------- Bagged retrain on 100% of train.csv (< 28 MB bundle) ----------
print("\nRetraining bagged models on 100% of train.csv for saved bundle...")
pipe = DualViewPipeline(imp_threshold=0.0008)
Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(train_sub, log_y, seed=SEED)

BAG_SEEDS = (101, 202, 303, 404)
SVR_SEEDS = (101, 202)
FOREST_SEEDS = (101,)

trained = {}
for m_idx, (name, view_type, _) in enumerate(get_fold_models(SEED)):
    if weights[m_idx] < 1e-6:
        trained[name] = []
        print(f"  {name:<16} -> 0 models (zero weight)")
        continue

    model_list = []
    if name == "ExtraTrees":
        for s in FOREST_SEEDS:
            m = ExtraTreesRegressor(
                n_estimators=160,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
                random_state=s,
            )
            m.fit(Xtr_tree.to_numpy(), log_y)
            model_list.append(("tree", m))
    elif name == "RandomForest":
        for s in FOREST_SEEDS:
            m = RandomForestRegressor(
                n_estimators=150,
                min_samples_leaf=3,
                max_features=0.55,
                n_jobs=2,
                random_state=s,
            )
            m.fit(Xtr_tree.to_numpy(), log_y)
            model_list.append(("tree", m))
    else:
        seeds = SVR_SEEDS if name == "SVRQT" else BAG_SEEDS
        for b_seed in seeds:
            m = get_fold_models(b_seed)[m_idx][2]
            if view_type == "hgb":
                m.fit(Xtr_hgb, log_y)
                model_list.append(("hgb", m))
            elif view_type == "hgb_poisson":
                m.fit(Xtr_hgb, np.expm1(log_y))
                model_list.append(("hgb_poisson", m))
            elif view_type == "cboost":
                m.fit(Xtr_hgb, log_y, cat_features=CAT_COLS, verbose=False)
                model_list.append(("cboost", m))
            else:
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
joblib.dump(bundle, "model_bundle.joblib", compress=9, protocol=4)

size_mb = os.path.getsize("model_bundle.joblib") / 1e6
print(f"Saved model_bundle.joblib ({size_mb:.1f} MB)")

# ---------- 2-Panel results_graph.png ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
ax1.scatter(val_y, holdout_pred, alpha=0.35, s=18, color="#059669", label="Projects")
diag = np.array((0.0, HOURS_CAP))
ax1.plot(diag, diag, "--", color="black", lw=1.4, label="Perfect (y = x)")

slope, intercept = np.polyfit(val_y, holdout_pred, 1)
x_line = np.linspace(0.0, HOURS_CAP, 100)
corr = float(pd.Series(val_y).corr(pd.Series(holdout_pred)))

ax1.plot(
    x_line,
    slope * x_line + intercept,
    color="#dc2626",
    lw=2.2,
    label=f"Trend (r = {corr:.2f})",
)
ax1.set_title(
    f"Actual vs. Predicted (RMSLE: {holdout_rmsle:.4f}, MAE: {holdout_mae:.2f})"
)
ax1.set_xlabel("Actual Hours")
ax1.set_ylabel("Predicted Hours")
ax1.set_xlim(0, 145)
ax1.set_ylim(0, 145)
ax1.legend()
ax1.grid(True, alpha=0.3)

w_ser = pd.Series(weights, index=model_names).sort_values()
ax2.barh(w_ser.index, w_ser.values, color="#2563eb")
ax2.set_title("Ensemble Blend Weights (convex, sum = 1)")
ax2.set_xlabel("Weight")
ax2.grid(True, axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("results_graph.png", dpi=150)
print("Saved 2-panel chart to results_graph.png!")
