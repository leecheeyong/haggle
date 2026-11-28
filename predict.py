import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

TEXT_COLS = [
    "commit_cadence", "primary_language", "framework", "hosting_type",
    "project_category", "author_prior_projects", "author_account_age_years",
]


def prepare_features(df):
    X = df.drop(
        columns=["project_id", "hours_spent", "log_hours", "hours_bucket"],
        errors="ignore",
    ).copy()

    # Count unmeasured cells before filling
    X["empty_cell_count"] = X.isna().sum(axis=1)

    # Custom effort features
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


def main():
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")

    y_train = train_df["hours_spent"].values
    # Transform target to log(1 + hours) so squared_error minimizes exact RMSLE
    y_train_log = np.log1p(y_train)

    X_train = prepare_features(train_df)
    X_test = prepare_features(test_df)

    # Align test dummy columns to match train exactly
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    medians = X_train.median()
    X_train = X_train.fillna(medians).fillna(0)
    X_test = X_test.fillna(medians).fillna(0)

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train_log)

    # Convert back from log(1 + hours) to hours using expm1, then cap
    preds_hours = np.expm1(model.predict(X_test))
    preds_hours = np.clip(preds_hours, max(0.0, y_train.min()), 140.7)

    output = pd.DataFrame({
        "project_id": test_df["project_id"],
        "hours_spent": np.round(preds_hours, 4),
    })
    output.to_csv("predictions.csv", index=False)
    print(f"Saved {len(output)} predictions to predictions.csv")


if __name__ == "__main__":
    main()
