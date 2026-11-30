import warnings
import numpy as np
import pandas as pd
import optuna
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, TargetEncoder
from sklearn.metrics import root_mean_squared_log_error

warnings.filterwarnings("ignore", category=ConvergenceWarning)

HOURS_CAP = 140.7
EXCLUDED_COLS = ("project_id", "hours_spent", "load_time_ms")
CAT_COLS = [
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
]

BOOL_COLS = [
    "uses_game_engine",
    "has_tests",
    "has_ci_config",
    "has_dockerfile",
    "has_backend",
    "has_database",
    "readme_has_install_instructions",
    "has_license",
    "has_docs_folder",
    "url_is_live",
    "has_custom_domain",
    "is_forked_from_template",
    "has_custom_art",
    "is_mobile_responsive",
    "is_multiplayer",
    "mentions_ai_api",
    "is_clone_or_tutorial",
]

BOOL_MAP = {
    True: 1.0,
    False: 0.0,
    "True": 1.0,
    "False": 0.0,
    "true": 1.0,
    "false": 0.0,
    1: 1.0,
    0: 0.0,
}

ORDINAL_MAPS = {
    "commit_cadence": {"sporadic": 1, "daily": 2, "frequent": 3},
    "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}

LOG1P_COLS = [
    "active_commit_days",
    "real_lines_added",
    "non_spike_lines",
    "steady_work",
    "lines_of_code",
    "meaningful_commits",
    "total_doc_words",
    "asset_size_mb",
    "commits_per_active_day",
    "loc_per_commit",
]

GROUP_MEDIAN_COLS = ["lines_of_code", "asset_size_mb"]


def rmsle_log(pred_log, y_log):
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


def add_domain_features(X):
    X = X.copy()
    for c in BOOL_COLS:
        if c in X.columns:
            X[c] = X[c].map(BOOL_MAP)
    for c, m in ORDINAL_MAPS.items():
        if c in X.columns:
            X[c] = X[c].map(m)

    X["empty_cells"] = X.isna().sum(axis=1)

    non_merge = (X["num_commits"] - X["num_merge_commits"].fillna(0)).clip(lower=0)
    X["non_merge_commits"] = non_merge
    X["steady_work"] = non_merge * X["median_lines_per_commit"]
    X["commit_consistency"] = X["median_lines_per_commit"] / (
        X["max_lines_in_one_commit"] + 1
    )
    X["idle_days"] = (X["project_span_days"] - X["active_commit_days"]).clip(lower=0)
    X["commits_per_active_day"] = X["num_commits"] / (X["active_commit_days"] + 1)
    X["active_span_ratio"] = X["active_commit_days"] / (X["project_span_days"] + 1)
    X["real_lines_added"] = X["lines_added_total"] * (1 - X["pct_code_in_first_commit"])
    X["non_spike_lines"] = (X["lines_added_total"] - X["max_lines_in_one_commit"]).clip(
        lower=0
    )
    X["max_commit_share"] = X["max_lines_in_one_commit"] / (X["lines_added_total"] + 1)
    X["meaningful_commits"] = X["num_commits"] * (1 - X["pct_generic_commit_msgs"])
    X["real_loc"] = X["lines_of_code"] * (1 - X["pct_code_in_first_commit"])
    X["exec_loc"] = X["lines_of_code"] * (
        1 - X["comment_line_ratio"].fillna(0).clip(0, 1)
    )
    X["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1)
    X["net_code_ratio"] = X["lines_of_code"] / (X["lines_added_total"] + 1)
    X["sustained_effort"] = np.log1p(X["active_commit_days"].clip(lower=0)) * np.log1p(
        X["real_lines_added"].clip(lower=0)
    )
    X["total_doc_words"] = X["description_word_count"].fillna(0) + X[
        "readme_word_count"
    ].fillna(0)
    X["readme_richness"] = (
        X["readme_num_headings"].fillna(0)
        + 2 * X["readme_num_images"].fillna(0)
        + X["readme_num_code_blocks"].fillna(0)
    )
    X["grind_share"] = X["pct_commits_weekend"].fillna(0) + X[
        "pct_commits_late_night"
    ].fillna(0)

    X["authentic_loc"] = (
        X["real_loc"]
        * (1 - 0.5 * X["is_clone_or_tutorial"].fillna(0))
        * (1 - 0.3 * X["is_forked_from_template"].fillna(0))
    )
    X["ai_loc_ratio"] = X["mentions_ai_api"].fillna(0) * X["real_loc"]

    X["del_add_ratio"] = X["lines_deleted_total"] / (X["lines_added_total"] + 1)
    X["loc_per_source_file"] = X["lines_of_code"] / (X["num_source_files"] + 1)
    X["commits_per_source_file"] = X["num_commits"] / (X["num_source_files"] + 1)
    X["branches_per_commit"] = X["num_branches"] / (X["num_commits"] + 1)
    X["issues_per_commit"] = X["num_issues"] / (X["num_commits"] + 1)
    X["prs_per_commit"] = X["num_pull_requests"] / (X["num_commits"] + 1)
    X["stars_per_commit"] = X["stars"] / (X["num_commits"] + 1)
    X["forks_per_commit"] = X["forks"] / (X["num_commits"] + 1)
    X["commit_authors_per_commit"] = X["num_commit_authors"] / (X["num_commits"] + 1)

    X["game_asset_effort"] = X["uses_game_engine"].fillna(0) * np.log1p(
        X["asset_size_mb"].clip(lower=0)
    )
    X["art_asset_effort"] = X["has_custom_art"].fillna(0) * np.log1p(
        X["asset_size_mb"].clip(lower=0)
    )
    X["img_asset_effort"] = X["num_image_files"] * np.log1p(
        X["asset_size_mb"].clip(lower=0)
    )
    X["audio_asset_effort"] = X["num_audio_files"] * np.log1p(
        X["asset_size_mb"].clip(lower=0)
    )
    X["model_asset_effort"] = X["num_3d_model_files"] * np.log1p(
        X["asset_size_mb"].clip(lower=0)
    )
    X["font_asset_effort"] = X["num_font_files"] * np.log1p(
        X["asset_size_mb"].clip(lower=0)
    )

    X["log_deps"] = np.log1p(X["num_dependencies"].clip(lower=0))
    X["log_pages"] = np.log1p(X["page_weight_kb"].clip(lower=0))
    X["log_desc_words"] = np.log1p(X["description_word_count"].clip(lower=0))
    X["pct_primary_lang"] = X["pct_primary_language"].fillna(0)
    X["log_test_files"] = np.log1p(X["num_test_files"].clip(lower=0))
    X["log_commit_authors"] = np.log1p(X["num_commit_authors"].clip(lower=0))

    X["has_git_history"] = (X["num_commits"].fillna(0) > 0).astype(float)
    X["has_readme"] = (X["readme_word_count"].fillna(0) > 0).astype(float)
    X["has_live_site"] = X["url_is_live"]

    for col in LOG1P_COLS:
        if col in X.columns:
            X[f"log_{col}"] = np.log1p(X[col].clip(lower=0))

    return X.replace([np.inf, -np.inf], np.nan)


def prepare_data(df, seed=1):
    """Prepare X_tree, X_hgb, X_qt views from raw dataframe."""
    raw_cols = [
        c
        for c in df.columns
        if c not in EXCLUDED_COLS
        and not c.endswith("_hours")
        and not c.endswith("_bucket")
    ]
    X = add_domain_features(df[raw_cols])
    y = df["hours_spent"].values
    log_y = np.log1p(y)

    if "project_category" in X.columns:
        for col in GROUP_MEDIAN_COLS:
            if col not in X.columns:
                continue
            med = X.groupby("project_category")[col].median()
            glob = float(X[col].median())
            mapped = X["project_category"].map(med).fillna(glob)
            X[f"{col}_vs_cat_median"] = X[col] / (mapped + 1.0)
            X[f"{col}_resid_cat_median"] = X[col] - mapped

    cats = X[CAT_COLS].fillna("missing").astype(str)
    try:
        te_cv = KFold(n_splits=5, shuffle=True, random_state=seed)
        te = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
        te_vals = te.fit_transform(cats, log_y)
    except Exception:
        te = TargetEncoder(target_type="continuous", smooth="auto", cv=5)
        te_vals = te.fit_transform(cats, log_y)

    te_cols = [f"te_{c}" for c in CAT_COLS]
    for idx, col_name in enumerate(te_cols):
        X[col_name] = te_vals[:, idx]

    cat_dtypes = {}
    for c in CAT_COLS:
        all_cats = sorted(set(cats[c].unique()) | {"missing"})
        cat_dtypes[c] = pd.CategoricalDtype(categories=all_cats)

    num_base = (
        X.drop(columns=CAT_COLS)
        .apply(pd.to_numeric, errors="coerce")
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
    )
    num_cols = [c for c in num_base.columns if num_base[c].nunique(dropna=True) > 1]
    X_qt = num_base[num_cols].copy()

    X_hgb = X_qt.copy()
    for c in CAT_COLS:
        X_hgb[c] = cats[c].astype(cat_dtypes[c])

    dummies = pd.get_dummies(cats, prefix=CAT_COLS).astype(float)
    dummy_cols = dummies.columns.tolist()
    X_all = pd.concat([X_qt, dummies], axis=1)

    selector = RandomForestRegressor(
        n_estimators=80, min_samples_leaf=3, n_jobs=2, random_state=seed
    )
    selector.fit(X_all.fillna(-1.0), log_y)
    imp = pd.Series(selector.feature_importances_, index=X_all.columns)
    tree_cols = [
        c for c in imp[imp >= 0.0008].index if X_all[c].nunique(dropna=True) > 1
    ]
    X_tree = X_all[tree_cols].fillna(-1.0)

    return X_tree, X_hgb, X_qt, log_y, y


def objective_extratrees(trial, X_tree, log_y, y):
    n_estimators = trial.suggest_int("n_estimators", 100, 400, step=50)
    min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 5)
    max_features = trial.suggest_float("max_features", 0.3, 0.9, step=0.05)

    model = ExtraTreesRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        n_jobs=2,
        random_state=42,
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y))

    for tr_idx, va_idx in kf.split(X_tree):
        model.fit(X_tree.iloc[tr_idx], log_y[tr_idx])
        oof_preds[va_idx] = model.predict(X_tree.iloc[va_idx])

    pred = np.expm1(np.clip(oof_preds, log_y.min(), log_y.max())).clip(0, HOURS_CAP)
    return root_mean_squared_log_error(y, pred)


def objective_histgb(trial, X_hgb, log_y, y, name="HistGB"):
    learning_rate = trial.suggest_float("learning_rate", 0.01, 0.1, log=True)
    max_iter = trial.suggest_int("max_iter", 200, 800, step=50)
    max_leaf_nodes = trial.suggest_int("max_leaf_nodes", 15, 63, step=2)
    min_samples_leaf = trial.suggest_int("min_samples_leaf", 10, 50, step=5)
    max_features = trial.suggest_float("max_features", 0.4, 1.0, step=0.05)
    l2_regularization = trial.suggest_float("l2_regularization", 0.1, 5.0, log=True)

    model = HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        l2_regularization=l2_regularization,
        categorical_features="from_dtype",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=42,
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y))

    for tr_idx, va_idx in kf.split(X_hgb):
        model.fit(X_hgb.iloc[tr_idx], log_y[tr_idx])
        oof_preds[va_idx] = model.predict(X_hgb.iloc[va_idx])

    pred = np.expm1(np.clip(oof_preds, log_y.min(), log_y.max())).clip(0, HOURS_CAP)
    return root_mean_squared_log_error(y, pred)


def objective_kernelridge(trial, X_qt, log_y, y):
    alpha = trial.suggest_float("alpha", 0.01, 10.0, log=True)
    gamma = trial.suggest_float("gamma", 0.0001, 0.1, log=True)
    kernel = trial.suggest_categorical("kernel", ["laplacian", "rbf"])

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(
            output_distribution="normal",
            n_quantiles=100,
            random_state=42,
        ),
        KernelRidge(kernel=kernel, alpha=alpha, gamma=gamma),
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y))

    for tr_idx, va_idx in kf.split(X_qt):
        model.fit(X_qt.iloc[tr_idx], log_y[tr_idx])
        oof_preds[va_idx] = model.predict(X_qt.iloc[va_idx])

    pred = np.expm1(np.clip(oof_preds, log_y.min(), log_y.max())).clip(0, HOURS_CAP)
    return root_mean_squared_log_error(y, pred)


def tune_model(model_name, X_tree, X_hgb, X_qt, log_y, y, n_trials=50):
    """Tune a specific model type."""
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
    )

    if model_name == "ExtraTrees":
        study.optimize(
            lambda t: objective_extratrees(t, X_tree, log_y, y),
            n_trials=n_trials,
            timeout=600,
        )
    elif model_name == "HistGB_Native":
        study.optimize(
            lambda t: objective_histgb(t, X_hgb, log_y, y),
            n_trials=n_trials,
            timeout=600,
        )
    elif model_name == "HistGB_Deep":
        study.optimize(
            lambda t: objective_histgb(t, X_hgb, log_y, y),
            n_trials=n_trials,
            timeout=600,
        )
    elif model_name == "KernelRidge":
        study.optimize(
            lambda t: objective_kernelridge(t, X_qt, log_y, y),
            n_trials=n_trials,
            timeout=600,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    print(f"\n{model_name} Best params: {study.best_params}")
    print(f"{model_name} Best RMSLE: {study.best_value:.5f}")
    return study.best_params, study.best_value


def main():
    df = pd.read_csv("train.csv")
    X_tree, X_hgb, X_qt, log_y, y = prepare_data(df, seed=1)

    print(
        f"Data prepared: X_tree={X_tree.shape}, X_hgb={X_hgb.shape}, X_qt={X_qt.shape}"
    )

    models_to_tune = ["ExtraTrees", "HistGB_Native", "HistGB_Deep", "KernelRidge"]
    best_params = {}
    best_scores = {}

    for model_name in models_to_tune:
        print(f"\n{'='*50}")
        print(f"Tuning {model_name}...")
        print(f"{'='*50}")
        params, score = tune_model(
            model_name, X_tree, X_hgb, X_qt, log_y, y, n_trials=10
        )
        best_params[model_name] = params
        best_scores[model_name] = score

        # Save intermediate results
        import json

        with open("optuna_best_params.json", "w") as f:
            json.dump(best_params, f, indent=2)

    print("\n\n=== SUMMARY ===")
    for name in models_to_tune:
        print(f"{name}: RMSLE={best_scores[name]:.5f}")
        print(f"  Params: {best_params[name]}")

    import json

    with open("optuna_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    print("\nSaved best params to optuna_best_params.json")


if __name__ == "__main__":
    main()
