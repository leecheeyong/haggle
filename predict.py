import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

CAT_COLS = [
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
]


def build_features(df):
    X = df.copy()
    X["empty_cells"] = X.isna().sum(axis=1)

    non_merge = (
        X["num_commits"] - X["num_merge_commits"].fillna(0)
    ).clip(lower=0)
    X["non_merge_commits"] = non_merge
    X["steady_work"] = non_merge * X["median_lines_per_commit"]
    X["commit_consistency"] = X["median_lines_per_commit"] / (
        X["max_lines_in_one_commit"] + 1
    )
    X["idle_days"] = (
        X["project_span_days"] - X["active_commit_days"]
    ).clip(lower=0)
    X["commits_per_active_day"] = X["num_commits"] / (
        X["active_commit_days"] + 1
    )
    X["active_span_ratio"] = X["active_commit_days"] / (
        X["project_span_days"] + 1
    )
    X["real_lines_added"] = X["lines_added_total"] * (
        1 - X["pct_code_in_first_commit"]
    )
    X["non_spike_lines"] = (
        X["lines_added_total"] - X["max_lines_in_one_commit"]
    ).clip(lower=0)
    X["max_commit_share"] = X["max_lines_in_one_commit"] / (
        X["lines_added_total"] + 1
    )
    X["meaningful_commits"] = X["num_commits"] * (
        1 - X["pct_generic_commit_msgs"]
    )
    X["real_loc"] = X["lines_of_code"] * (
        1 - X["pct_code_in_first_commit"]
    )
    X["exec_loc"] = X["lines_of_code"] * (
        1 - X["comment_line_ratio"].fillna(0).clip(0, 1)
    )
    X["loc_per_commit"] = X["lines_of_code"] / (
        X["num_commits"] + 1
    )
    X["net_code_ratio"] = X["lines_of_code"] / (
        X["lines_added_total"] + 1
    )
    X["sustained_effort"] = np.log1p(
        X["active_commit_days"].clip(lower=0)
    ) * np.log1p(X["real_lines_added"].clip(lower=0))
    X["total_doc_words"] = X["description_word_count"].fillna(
        0
    ) + X["readme_word_count"].fillna(0)
    X["readme_richness"] = (
        X["readme_num_headings"].fillna(0)
        + 2 * X["readme_num_images"].fillna(0)
        + X["readme_num_code_blocks"].fillna(0)
    )
    X["grind_share"] = X["pct_commits_weekend"].fillna(
        0
    ) + X["pct_commits_late_night"].fillna(0)

    for col in [
        "active_commit_days",
        "real_lines_added",
        "non_spike_lines",
        "steady_work",
        "lines_of_code",
        "meaningful_commits",
        "total_doc_words",
        "asset_size_mb",
    ]:
        if col in X.columns:
            X[f"log_{col}"] = np.log1p(X[col].clip(lower=0))

    cadence_map = {"sporadic": 1, "daily": 2, "frequent": 3}
    prior_map = {"0": 0, "1-2": 1, "3-5": 2, "6+": 3}
    age_map = {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3}

    X["commit_cadence"] = X["commit_cadence"].map(cadence_map)
    X["author_prior_projects"] = X["author_prior_projects"].map(
        prior_map
    )
    X["author_account_age_years"] = X[
        "author_account_age_years"
    ].map(age_map)

    return pd.get_dummies(X, dummy_na=True).astype(float)


def get_fold_models(seed):
    return [
        (
            "filled",
            ExtraTreesRegressor(
                n_estimators=220,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=-1,
                random_state=seed,
            ),
        ),
        (
            "filled",
            RandomForestRegressor(
                n_estimators=220,
                min_samples_leaf=3,
                max_features=0.6,
                n_jobs=-1,
                random_state=seed,
            ),
        ),
        (
            "nan_ok",
            HistGradientBoostingRegressor(
                learning_rate=0.025,
                max_iter=700,
                max_leaf_nodes=18,
                min_samples_leaf=28,
                max_features=0.75,
                l2_regularization=10.0,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=30,
                random_state=seed,
            ),
        ),
        (
            "nan_ok",
            HistGradientBoostingRegressor(
                learning_rate=0.025,
                max_iter=700,
                max_leaf_nodes=35,
                min_samples_leaf=16,
                max_features=0.6,
                l2_regularization=3.0,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=30,
                random_state=seed + 50,
            ),
        ),
        (
            "nan_ok",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    alpha=3.0,
                    learning_rate_init=0.003,
                    max_iter=200,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=seed,
                ),
            ),
        ),
        (
            "nan_ok",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-1, 4, 25)),
            ),
        ),
    ]


def main():
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")

    # Select only columns present in test_df (excludes train-only labels!)
    raw_cols = [
        c
        for c in test_df.columns
        if c not in ("project_id", "load_time_ms")
    ]

    y_train = train_df["hours_spent"].values
    log_y = np.log1p(y_train)

    X_train = build_features(train_df[raw_cols])
    X_test = build_features(test_df[raw_cols])
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    tr_cats = train_df[CAT_COLS].fillna("missing").astype(str)
    te_cats = test_df[CAT_COLS].fillna("missing").astype(str)

    te_cv = KFold(n_splits=5, shuffle=True, random_state=1)
    te = TargetEncoder(
        target_type="continuous", smooth="auto", cv=te_cv
    )
    te_names = [f"te_{c}" for c in CAT_COLS]
    try:
        te_cv = KFold(n_splits=5, shuffle=True, random_state=1)
        te = TargetEncoder(
            target_type="continuous", smooth="auto", cv=te_cv
        )
        X_train[te_names] = te.fit_transform(tr_cats, log_y)
    except Exception:
        te = TargetEncoder(
            target_type="continuous", smooth="auto", cv=5
        )
        X_train[te_names] = te.fit_transform(tr_cats, log_y)
    X_test[te_names] = te.transform(te_cats)


    selector = RandomForestRegressor(
        n_estimators=120,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=1,
    )
    selector.fit(X_train.fillna(-1), log_y)
    imp = pd.Series(
        selector.feature_importances_, index=X_train.columns
    )
    good_cols = imp[imp >= 0.0008].index.tolist()

    X_tr = X_train[good_cols].to_numpy()
    X_te = X_test[good_cols].to_numpy()
    X_tr_fill = X_train[good_cols].fillna(-1).to_numpy()
    X_te_fill = X_test[good_cols].fillna(-1).to_numpy()

    n_models = len(get_fold_models(42))
    kf = KFold(n_splits=5, shuffle=True, random_state=1)
    oof_log = np.zeros((len(X_tr), n_models))
    test_log = np.zeros((len(X_te), n_models))

    for fold, (f_tr, f_va) in enumerate(kf.split(X_tr)):
        for m_idx, (mode, mdl) in enumerate(
            get_fold_models(42 + fold)
        ):
            if mode == "filled":
                mdl.fit(X_tr_fill[f_tr], log_y[f_tr])
                oof_log[f_va, m_idx] = mdl.predict(X_tr_fill[f_va])
                test_log[:, m_idx] += mdl.predict(X_te_fill) / 5.0
            else:
                mdl.fit(X_tr[f_tr], log_y[f_tr])
                oof_log[f_va, m_idx] = mdl.predict(X_tr[f_va])
                test_log[:, m_idx] += mdl.predict(X_te) / 5.0

    meta = RidgeCV(alphas=np.logspace(-2, 3, 25))
    meta.fit(oof_log, log_y)

    min_h = float(max(0.0, np.min(y_train)))
    preds = np.expm1(meta.predict(test_log)).clip(min_h, 140.7)

    out = pd.DataFrame({
        "project_id": test_df["project_id"],
        "hours_spent": np.round(preds, 4),
    })
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(out)} predictions to predictions.csv")


if __name__ == "__main__":
    main()
