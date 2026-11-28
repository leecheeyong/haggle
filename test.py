import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import root_mean_squared_log_error, mean_absolute_error

from pipeline_utils import (
    DualViewPipeline,
    get_fold_models,
    learn_blend_weights,
    rmsle_log,
    EXCLUDED_COLS,
    HOURS_CAP,
    CAT_COLS,
)

t0 = time.time()
df = pd.read_csv("./train.csv")
y = df["hours_spent"].values
log_y = np.log1p(y)

raw_cols = [
    c
    for c in df.columns
    if c not in EXCLUDED_COLS and not c.endswith("_hours") and not c.endswith("_bucket")
]

N_SPLITS = 10
SEED = 1
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

model_names = [n for n, _, _ in get_fold_models(1)]
n_models = len(model_names)
oof_log = np.zeros((len(df), n_models))

for fold, (tr_idx, va_idx) in enumerate(kf.split(df)):
    tr_df = df.iloc[tr_idx].reset_index(drop=True)
    va_df = df.iloc[va_idx].reset_index(drop=True)
    y_tr = log_y[tr_idx]
    y_va = y[va_idx]

    pipe = DualViewPipeline(imp_threshold=0.0008)
    Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(tr_df, y_tr, seed=42 + fold)
    Xva_tree, Xva_hgb, Xva_qt = pipe.transform(va_df)

    for m_idx, (name, view_type, model) in enumerate(get_fold_models(42 + fold)):
        cat_feats = CAT_COLS if (name == "CatBoost") else None
        fit_kwargs = {"cat_features": cat_feats} if cat_feats else {}
        if view_type == "tree":
            model.fit(Xtr_tree.to_numpy(), y_tr)
            oof_log[va_idx, m_idx] = model.predict(Xva_tree.to_numpy())
        elif view_type == "hgb":
            model.fit(Xtr_hgb, y_tr, **fit_kwargs)
            oof_log[va_idx, m_idx] = model.predict(Xva_hgb)
        elif view_type == "cboost":
            model.fit(Xtr_hgb, y_tr, cat_features=CAT_COLS, verbose=False)
            oof_log[va_idx, m_idx] = model.predict(Xva_hgb)
        else:
            model.fit(Xtr_qt.to_numpy(), y_tr)
            oof_log[va_idx, m_idx] = model.predict(Xva_qt.to_numpy())

for m_idx, name in enumerate(model_names):
    p = np.expm1(np.clip(oof_log[:, m_idx], log_y.min(), log_y.max())).clip(
        0, HOURS_CAP
    )
    print(f"10-Fold OOF {name:<14} -> RMSLE: {root_mean_squared_log_error(y, p):.5f}")

weights, blended = learn_blend_weights(oof_log, log_y)
blended_pred = np.clip(oof_log @ weights, log_y.min(), log_y.max())
blended_hours = np.expm1(blended_pred).clip(0, HOURS_CAP)
oof_rmsle = root_mean_squared_log_error(y, blended_hours)
print(f"\nBlend weights: {np.round(weights, 4)}")
print(f"10-Fold OOF Blended RMSLE: {oof_rmsle:.5f}")
print(f"Finished OOF in {time.time() - t0:.1f} seconds!")

holdout_df, val_df, holdout_y, val_y = train_test_split(
    df[raw_cols], y, test_size=0.2, random_state=SEED
)
holdout_log_y = np.log1p(holdout_y)
pipe = DualViewPipeline(imp_threshold=0.0008)
Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(holdout_df, holdout_log_y, seed=1)
Xva_tree, Xva_hgb, Xva_qt = pipe.transform(val_df)

fold_preds = np.zeros((len(val_df), n_models))
for m_idx, (name, view_type, model) in enumerate(get_fold_models(1)):
    cat_feats = CAT_COLS if (name == "CatBoost") else None
    fit_kwargs = {"cat_features": cat_feats} if cat_feats else {}
    if view_type == "tree":
        model.fit(Xtr_tree.to_numpy(), holdout_log_y)
        fold_preds[:, m_idx] = model.predict(Xva_tree.to_numpy())
    elif view_type == "hgb":
        model.fit(Xtr_hgb, holdout_log_y, **fit_kwargs)
        fold_preds[:, m_idx] = model.predict(Xva_hgb)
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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
ax1.scatter(val_y, holdout_pred, alpha=0.35, s=18, color="#059669", label="Projects")
diag = np.array([0.0, 140.7])
ax1.plot(diag, diag, "--", color="black", lw=1.4, label="Perfect (y = x)")
slope, intercept = np.polyfit(val_y, holdout_pred, 1)
x_line = np.linspace(0, 140.7, 100)
corr = np.corrcoef(val_y, holdout_pred).item(1)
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
