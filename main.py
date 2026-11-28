import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

train_df = pd.read_csv("train.csv")

TEXT_COLS = [
    "commit_cadence",
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
    "author_prior_projects",
    "author_account_age_years",
]


def rmsle(y_true, y_pred):
    """Exact competition metric: lower wins."""
    y_pred_safe = np.clip(y_pred, 0, 140.7)
    return np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred_safe)) ** 2))


def prepare_features(df):
    X = df.drop(
        columns=["project_id", "hours_spent", "log_hours", "hours_bucket"],
        errors="ignore",
    ).copy()

    # Empty cell count before filling (dead link / no README / no git)
    X["empty_cell_count"] = X.isna().sum(axis=1)

    # Helpful ratios
    X["commits_per_day"] = X["num_commits"] / (X["active_commit_days"] + 1)
    X["real_lines_added"] = X["lines_added_total"] * (1 - X["pct_code_in_first_commit"])

    for col in TEXT_COLS:
        X[col] = X[col].fillna("missing").astype(str)
    X = pd.get_dummies(X, columns=TEXT_COLS)

    bool_map = {"True": 1, "False": 0, "true": 1, "false": 0, True: 1, False: 0}
    for col in X.columns:
        if X[col].dtype == object or X[col].dtype == bool:
            X[col] = X[col].map(bool_map)
        X[col] = pd.to_numeric(X[col], errors="coerce")

    return X


y = train_df["hours_spent"].values
X = prepare_features(train_df)

# Stratified split using hours_bucket so validation has the same project sizes
train_X, val_X, train_y, val_y = train_test_split(
    X, y, test_size=0.2, stratify=train_df["hours_bucket"], random_state=42
)

medians = train_X.median()
train_X = train_X.fillna(medians).fillna(0)
val_X = val_X.fillna(medians).fillna(0)

min_h = train_y.min()

# 1. Baseline: Decision Tree on raw hours
dt = DecisionTreeRegressor(max_leaf_nodes=50, random_state=42)
dt.fit(train_X, train_y)
dt_preds = np.clip(dt.predict(val_X), min_h, 140.7)
print(f"1. Decision Tree (raw target)      RMSLE: {rmsle(val_y, dt_preds):.4f}")

# 2. Random Forest on raw hours
rf_raw = RandomForestRegressor(
    n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42
)
rf_raw.fit(train_X, train_y)
rf_raw_preds = np.clip(rf_raw.predict(val_X), min_h, 140.7)
print(f"2. Random Forest (raw target)      RMSLE: {rmsle(val_y, rf_raw_preds):.4f}")

# 3. Random Forest trained on log1p(hours_spent) -> directly optimizes RMSLE!
rf_log = RandomForestRegressor(
    n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42
)
rf_log.fit(train_X, np.log1p(train_y))
rf_log_preds = np.clip(np.expm1(rf_log.predict(val_X)), min_h, 140.7)
print(f"3. Random Forest (log1p target)    RMSLE: {rmsle(val_y, rf_log_preds):.4f}")
