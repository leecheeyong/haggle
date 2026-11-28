import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error

projects_data = pd.read_csv("./train.csv")
y = projects_data["hours_spent"]

# 1. Start with features minus ID, answers, and noisy load_time_ms
X = projects_data.drop(
    columns=["project_id", "hours_spent", "log_hours", "hours_bucket", "load_time_ms"]
).copy()

# Count empty cells BEFORE encoding
X["empty_cells"] = X.isna().sum(axis=1)

# 2. Keep the custom features that ranked #2 and #5 in your printout!
X["commits_per_active_day"] = X["num_commits"] / (X["active_commit_days"] + 1)
X["active_span_ratio"] = X["active_commit_days"] / (X["project_span_days"] + 1)
X["real_lines_added"] = X["lines_added_total"] * (1 - X["pct_code_in_first_commit"])
X["meaningful_commits"] = X["num_commits"] * (1 - X["pct_generic_commit_msgs"])
X["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1)

# Map ordered ranks
X["commit_cadence"] = X["commit_cadence"].map({"sporadic": 1, "daily": 2, "frequent": 3})
X["author_prior_projects"] = X["author_prior_projects"].map({"0": 0, "1-2": 1, "3-5": 2, "6+": 3})
X["author_account_age_years"] = X["author_account_age_years"].map({"<1": 0, "1-2": 1, "3-5": 2, "6+": 3})

# Keep dummy_na=True (worked great in your 0.6593 run!) and keep numeric NaNs intact
X = pd.get_dummies(X, dummy_na=True).astype(float)

# 3. EXACT SAME split as your 0.6593 run for a fair comparison!
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)
log_train_y = np.log1p(train_y)

# 4. Automatic Noise Filter: find & drop weak/zero-importance columns using ONLY train_X
selector_rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=1)
selector_rf.fit(train_X.fillna(-1), log_train_y)

importances = pd.Series(selector_rf.feature_importances_, index=train_X.columns)
good_cols = importances[importances >= 0.002].index.tolist()
dropped_count = len(X.columns) - len(good_cols)
print(f"Kept {len(good_cols)} strong features, dropped {dropped_count} noisy features!")
train_X_clean = train_X[good_cols]
val_X_clean = val_X[good_cols]

# 5. Retrain Random Forest on clean features only
rf_model = RandomForestRegressor(
    n_estimators=400,
    min_samples_leaf=3,
    max_features=0.7,
    n_jobs=-1,
    random_state=1,
)
rf_model.fit(train_X_clean.fillna(-1), log_train_y)
rf_pred = np.expm1(rf_model.predict(val_X_clean.fillna(-1))).clip(0, 140.7)

# 6. HistGradientBoosting WITH early_stopping=True so it stops before overfitting!
hgb_model = HistGradientBoostingRegressor(
    learning_rate=0.03,
    max_iter=600,
    max_leaf_nodes=25,
    min_samples_leaf=25,
    l2_regularization=5.0,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=25,
    random_state=1,
)
hgb_model.fit(train_X_clean, log_train_y)
hgb_pred = np.expm1(hgb_model.predict(val_X_clean)).clip(0, 140.7)

# Find best blend weight automatically on validation check
blend_pred = (0.5 * rf_pred + 0.5 * hgb_pred).clip(0, 140.7)

print(f"Clean Random Forest -> RMSLE: {root_mean_squared_log_error(val_y, rf_pred):.4f} | MAE: {mean_absolute_error(val_y, rf_pred):.2f}")
print(f"Clean HistGradBoost -> RMSLE: {root_mean_squared_log_error(val_y, hgb_pred):.4f} | MAE: {mean_absolute_error(val_y, hgb_pred):.2f}")
print(f"50/50 Blend         -> RMSLE: {root_mean_squared_log_error(val_y, blend_pred):.4f} | MAE: {mean_absolute_error(val_y, blend_pred):.2f}")

# 7. Save updated graph
best_pred = blend_pred
rmsle = root_mean_squared_log_error(val_y, best_pred)
mae = mean_absolute_error(val_y, best_pred)

plt.figure(figsize=(8, 6))
plt.scatter(val_y, best_pred, alpha=0.35, s=20, color="#2563eb", label="Validation projects")
plt.plot([0, 140.7], [0, 140.7], "--", color="black", linewidth=1.5, label="Perfect match (y = x)")

slope, intercept = np.polyfit(val_y, best_pred, 1)
x_line = np.linspace(0, 140.7, 100)
corr = np.corrcoef(val_y, best_pred).item(1)
plt.plot(x_line, slope * x_line + intercept, color="#dc2626", linewidth=2.2, label=f"Trend line (r = {corr:.2f})")

plt.title(f"Noise-Pruned Model (RMSLE: {rmsle:.4f}, MAE: {mae:.2f})")
plt.xlabel("Actual Reviewer-Approved Hours")
plt.ylabel("Model Predicted Hours")
plt.xlim(0, 145)
plt.ylim(0, 145)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("correlation_graph.png", dpi=150)
