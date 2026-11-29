import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold, train_test_split

from pipeline_utils import (
    EXCLUDED_COLS,
    DualViewPipeline,
    fit_and_predict_model,
    fit_bounded_de_shrinkage,
    get_fold_models,
    learn_blend_weights,
    make_y_bins,
)

t0 = time.time()
df = pd.read_csv("train.csv")
y = np.clip(df["hours_spent"].values.astype(float), 0.0, None)
log_y = np.log1p(y)
hours_min = float(np.min(y))
hours_max = float(np.max(y))

raw_cols = [
    c
    for c in df.columns
    if c not in EXCLUDED_COLS and not c.endswith("_hours") and not c.endswith("_bucket")
]
train_sub = df[raw_cols].copy()

# ---------- 10-Fold Stratified CV OOF ----------
N_SPLITS = 10
SEED = 1
IMP_THRESHOLD = 0.0008

y_bins = make_y_bins(log_y, n_bins=20)
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

model_names = [n for n, _, _ in get_fold_models(SEED)]
n_models = len(model_names)
oof_log = np.zeros((len(train_sub), n_models))

print(
    f"Running {N_SPLITS}-Fold Stratified CV on {len(train_sub)} rows "
    f"across {n_models} bounded models..."
)
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_sub, y_bins)):
    tr_df = train_sub.iloc[tr_idx].reset_index(drop=True)
    va_df = train_sub.iloc[va_idx].reset_index(drop=True)
    y_tr = log_y[tr_idx]

    pipe_fold = DualViewPipeline(imp_threshold=IMP_THRESHOLD)
    Xtr_views = pipe_fold.fit_transform(tr_df, y_tr, seed=42 + fold)
    Xva_views = pipe_fold.transform(va_df)

    for m_idx, (name, view_type, model) in enumerate(get_fold_models(42 + fold)):
        oof_log[va_idx, m_idx] = fit_and_predict_model(
            view_type, model, Xtr_views, y_tr, Xva_views
        )
    print(f"  Completed fold {fold + 1}/{N_SPLITS} ({time.time() - t0:.1f}s)")

print("\n--- Individual 10-Fold OOF Scores ---")
for m_idx, name in enumerate(model_names):
    p = np.expm1(np.clip(oof_log[:, m_idx], log_y.min(), log_y.max())).clip(
        hours_min, hours_max
    )
    print(f"10-Fold OOF {name:<16} -> RMSLE: {root_mean_squared_log_error(y, p):.5f}")

weights, _ = learn_blend_weights(oof_log, log_y)
calib_a, calib_b, calibrated_oof = fit_bounded_de_shrinkage(oof_log @ weights, log_y)

blended_hours = np.expm1(calibrated_oof).clip(hours_min, hours_max)
oof_rmsle = root_mean_squared_log_error(y, blended_hours)

print("\n--- Final Learned Blend Weights ---")
for name, w in zip(model_names, weights):
    print(f"  {name:<16}: {w:.4f}")
print(f"\n10-Fold OOF Final Ensemble RMSLE: {oof_rmsle:.5f}")
print(f"Finished CV in {time.time() - t0:.1f} seconds!")

# ---------- Holdout sanity check (random_state=1) ----------
holdout_df, val_df, holdout_y, val_y = train_test_split(
    train_sub, y, test_size=0.2, random_state=SEED
)
holdout_log_y = np.log1p(holdout_y)

pipe_ho = DualViewPipeline(imp_threshold=IMP_THRESHOLD)
Xtr_ho = pipe_ho.fit_transform(holdout_df, holdout_log_y, seed=SEED)
Xva_ho = pipe_ho.transform(val_df)

HO_SEEDS = (101, 202, 303, 404)
HO_ET_SEEDS = (101, 202)
HO_SVR_SEEDS = (101, 202)

fold_preds = np.zeros((len(val_df), n_models))
for m_idx, name in enumerate(model_names):
    if weights[m_idx] < 1e-6:
        continue
    if name == "ExtraTrees":
        seeds_to_run = HO_ET_SEEDS
    elif name == "SVR_QT":
        seeds_to_run = HO_SVR_SEEDS
    else:
        seeds_to_run = HO_SEEDS

    seed_pred = np.zeros(len(val_df))
    for s in seeds_to_run:
        _, view_type, model = get_fold_models(s)[m_idx]
        seed_pred += fit_and_predict_model(
            view_type, model, Xtr_ho, holdout_log_y, Xva_ho
        )
    fold_preds[:, m_idx] = seed_pred / len(seeds_to_run)

raw_ho_blend = fold_preds @ weights
holdout_blend = np.clip(
    calib_a * raw_ho_blend + calib_b, holdout_log_y.min(), holdout_log_y.max()
)
holdout_pred = np.expm1(holdout_blend).clip(hours_min, float(np.max(holdout_y)))
holdout_rmsle = root_mean_squared_log_error(val_y, holdout_pred)
holdout_mae = mean_absolute_error(val_y, holdout_pred)
print(f"Holdout (random_state=1) RMSLE: {holdout_rmsle:.5f} | MAE: {holdout_mae:.2f}")

# ---------- Smart Multi-Seed Retrain on 100% of train.csv ----------
print("\nRetraining smart-budgeted models on 100% of train.csv...")
pipe = DualViewPipeline(imp_threshold=IMP_THRESHOLD)
Xtr_full = pipe.fit_transform(train_sub, log_y, seed=SEED)

BAG_SEEDS = (101, 202, 303, 404, 505, 606)
SVR_SEEDS = (101, 202)  # SVR is a convex QP; 2 seeds saves ~12 MB for ExtraTrees!
ET_SEEDS = (101, 202)

trained = {}
for m_idx, (name, view_type, _) in enumerate(get_fold_models(SEED)):
    if weights[m_idx] < 1e-6:
        trained[name] = []
        print(f"  {name:<16} -> 0 models (zero weight)")
        continue

    model_list = []
    if name == "ExtraTrees":
        for s in ET_SEEDS:
            m = ExtraTreesRegressor(
                n_estimators=150,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
                random_state=s,
            )
            fit_and_predict_model("tree", m, Xtr_full, log_y, Xva_views=None)
            model_list.append(("tree", m))
    else:
        seeds = SVR_SEEDS if name == "SVR_QT" else BAG_SEEDS
        for b_seed in seeds:
            _, v_type, m = get_fold_models(b_seed)[m_idx]
            fit_and_predict_model(v_type, m, Xtr_full, log_y, Xva_views=None)
            tag = v_type if v_type in ("tree", "hgb", "hgb_poisson", "cboost") else "qt"
            model_list.append((tag, m))

    trained[name] = model_list
    print(
        f"  {name:<16} -> {len(model_list)} bagged models (weight={weights[m_idx]:.4f})"
    )

bundle = {
    "trained": trained,
    "pipe": pipe,
    "weights": weights,
    "calib_a": calib_a,
    "calib_b": calib_b,
    "model_names": model_names,
    "raw_cols": raw_cols,
    "log_y_min": float(log_y.min()),
    "log_y_max": float(log_y.max()),
    "hours_min": hours_min,
    "hours_max": hours_max,
}
joblib.dump(bundle, "model_bundle.joblib", compress=9)

size_mb = os.path.getsize("model_bundle.joblib") / 1e6
print(f"Saved model_bundle.joblib ({size_mb:.1f} MB)")

# ---------- 2-Panel results_graph.png ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
ax1.scatter(val_y, holdout_pred, alpha=0.35, s=18, color="#059669", label="Projects")
diag = np.array((0.0, hours_max))
ax1.plot(diag, diag, "--", color="black", lw=1.4, label="Perfect (y = x)")

slope, intercept = np.polyfit(val_y, holdout_pred, 1)
x_line = np.linspace(0.0, hours_max, 100)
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
ax1.set_xlim(0, hours_max * 1.03)
ax1.set_ylim(0, hours_max * 1.03)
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
