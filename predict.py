import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)


def build_features(df):
    drop_cols = [
        "project_id",
        "hours_spent",
        "log_hours",
        "hours_bucket",
        "load_time_ms",
    ]
    X = df.drop(columns=drop_cols, errors="ignore").copy()

    # Count unmeasured cells before encoding
    X["empty_cells"] = X.isna().sum(axis=1)

    # Custom effort & anti-spam features
    X["commits_per_active_day"] = X["num_commits"] / (
        X["active_commit_days"] + 1
    )
    X["active_span_ratio"] = X["active_commit_days"] / (
        X["project_span_days"] + 1
    )
    X["real_lines_added"] = X["lines_added_total"] * (
        1 - X["pct_code_in_first_commit"]
    )
    X["meaningful_commits"] = X["num_commits"] * (
        1 - X["pct_generic_commit_msgs"]
    )
    X["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1)

    # Map ordered categories to numeric ranks
    cadence_map = {"sporadic": 1, "daily": 2, "frequent": 3}
    prior_map = {"0": 0, "1-2": 1, "3-5": 2, "6+": 3}
    age_map = {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3}

    X["commit_cadence"] = X["commit_cadence"].map(cadence_map)
    X["author_prior_projects"] = X["author_prior_projects"].map(prior_map)
    X["author_account_age_years"] = X["author_account_age_years"].map(age_map)

    X = pd.get_dummies(X, dummy_na=True).astype(float)
    return X


def main():
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")

    y_train = train_df["hours_spent"].values
    log_y = np.log1p(y_train)

    X_train = build_features(train_df)
    X_test = build_features(test_df)

    # Align test columns to match train columns exactly
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    # 1. Prune noisy features (< 0.002 importance)
    selector = RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=1,
    )
    selector.fit(X_train.fillna(-1), log_y)

    importances = pd.Series(
        selector.feature_importances_, index=X_train.columns
    )
    good_cols = importances[importances >= 0.002].index.tolist()

    X_tr_clean = X_train[good_cols]
    X_te_clean = X_test[good_cols]

    # 2. Train Clean Random Forest
    rf_model = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=3,
        max_features=0.7,
        n_jobs=-1,
        random_state=1,
    )
    rf_model.fit(X_tr_clean.fillna(-1), log_y)
    rf_preds = np.expm1(rf_model.predict(X_te_clean.fillna(-1)))

    # 3. Train Clean HistGradientBoosting with early stopping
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
    hgb_model.fit(X_tr_clean, log_y)
    hgb_preds = np.expm1(hgb_model.predict(X_te_clean))

    # 4. 50/50 Blend + cap to [min_hours, 140.7]
    min_h = float(max(0.0, np.min(y_train)))
    final_preds = (0.5 * rf_preds + 0.5 * hgb_preds).clip(min_h, 140.7)

    # 5. Save predictions.csv
    output = pd.DataFrame({
        "project_id": test_df["project_id"],
        "hours_spent": np.round(final_preds, 4),
    })
    output.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(output)} rows to predictions.csv")


if __name__ == "__main__":
    main()
