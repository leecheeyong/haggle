import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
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


def get_models_original(seed):
    """Original model configs from pipeline_utils.py"""
    return [
        (
            "ExtraTrees",
            "tree",
            ExtraTreesRegressor(
                n_estimators=250,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
                random_state=seed,
            ),
        ),
        (
            "HistGB_Native",
            "hgb",
            HistGradientBoostingRegressor(
                learning_rate=0.03,
                max_iter=500,
                max_leaf_nodes=31,
                min_samples_leaf=24,
                max_features=0.75,
                l2_regularization=2.0,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed,
            ),
        ),
        (
            "HistGB_Deep",
            "hgb",
            HistGradientBoostingRegressor(
                learning_rate=0.02,
                max_iter=550,
                max_leaf_nodes=47,
                min_samples_leaf=15,
                max_features=0.6,
                l2_regularization=1.0,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed + 77,
            ),
        ),
        (
            "KernelRidge",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median"),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                KernelRidge(kernel="laplacian", alpha=0.5, gamma=0.004),
            ),
        ),
    ]


def get_models_tuned(seed):
    """Tuned model configs from Optuna"""
    return [
        (
            "ExtraTrees",
            "tree",
            ExtraTreesRegressor(
                n_estimators=150,
                min_samples_leaf=2,
                max_features=0.6,
                n_jobs=2,
                random_state=seed,
            ),
        ),
        (
            "HistGB_Native",
            "hgb",
            HistGradientBoostingRegressor(
                learning_rate=0.011430983876313222,
                max_iter=750,
                max_leaf_nodes=45,
                min_samples_leaf=40,
                max_features=0.4,
                l2_regularization=4.44475416669081,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed,
            ),
        ),
        (
            "HistGB_Deep",
            "hgb",
            HistGradientBoostingRegressor(
                learning_rate=0.011430983876313222,
                max_iter=750,
                max_leaf_nodes=45,
                min_samples_leaf=40,
                max_features=0.4,
                l2_regularization=4.44475416669081,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed + 77,
            ),
        ),
        (
            "KernelRidge",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median"),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                KernelRidge(
                    kernel="laplacian",
                    alpha=0.08200518402245831,
                    gamma=0.00019634341572933326,
                ),
            ),
        ),
    ]


def run_cv(model_getter, X_tree, X_hgb, X_qt, log_y, y, n_splits=10, seed=1):
    """Run cross-validation and return OOF predictions."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = model_getter(1)
    model_names = [n for n, _, _ in models]
    n_models = len(model_names)
    oof_log = np.zeros((len(y), n_models))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tree)):
        Xtr_tree = X_tree.iloc[tr_idx]
        Xva_tree = X_tree.iloc[va_idx]
        Xtr_hgb = X_hgb.iloc[tr_idx]
        Xva_hgb = X_hgb.iloc[va_idx]
        Xtr_qt = X_qt.iloc[tr_idx]
        Xva_qt = X_qt.iloc[va_idx]
        y_tr = log_y[tr_idx]

        for m_idx, (name, view_type, model) in enumerate(model_getter(42 + fold)):
            if view_type == "tree":
                model.fit(Xtr_tree, y_tr)
                oof_log[va_idx, m_idx] = model.predict(Xva_tree)
            elif view_type == "hgb":
                model.fit(Xtr_hgb, y_tr)
                oof_log[va_idx, m_idx] = model.predict(Xva_hgb)
            else:
                model.fit(Xtr_qt, y_tr)
                oof_log[va_idx, m_idx] = model.predict(Xva_qt)

    return oof_log, model_names


def test_blending(oof_log, y, log_y, model_names, name):
    """Test different blending strategies."""
    n_models = oof_log.shape[1]
    print(f"\n{'='*60}")
    print(f"Blending: {name}")
    print(f"{'='*60}")

    # Individual scores
    for m_idx, m_name in enumerate(model_names):
        p = np.expm1(np.clip(oof_log[:, m_idx], log_y.min(), log_y.max())).clip(
            0, HOURS_CAP
        )
        rmsle = root_mean_squared_log_error(y, p)
        print(f"  {m_name}: {rmsle:.5f}")

    # 1. Equal weights
    w_eq = np.full(n_models, 1.0 / n_models)
    p_eq = np.expm1(np.clip(oof_log @ w_eq, log_y.min(), log_y.max())).clip(
        0, HOURS_CAP
    )
    print(f"  Equal weights: {root_mean_squared_log_error(y, p_eq):.5f}")

    # 2. NNLS
    try:
        w_nnls, _ = nnls(oof_log, log_y)
        if w_nnls.sum() > 0:
            w_nnls = w_nnls / w_nnls.sum()
            p_nnls = np.expm1(np.clip(oof_log @ w_nnls, log_y.min(), log_y.max())).clip(
                0, HOURS_CAP
            )
            print(
                f"  NNLS: {root_mean_squared_log_error(y, p_nnls):.5f} | weights: {np.round(w_nnls, 4)}"
            )
    except Exception as e:
        print(f"  NNLS failed: {e}")

    # 3. SLSQP (convex optimization)
    def _solve_slsqp(X_mat, y_vec):
        _, n_m = X_mat.shape
        w0 = np.full(n_m, 1.0 / n_m)
        starts = [w0]
        try:
            w_nnls, _ = nnls(X_mat, y_vec)
            if w_nnls.sum() > 0:
                starts.append(w_nnls / w_nnls.sum())
        except Exception:
            pass

        cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
        bounds = [(0.0, 1.0)] * n_m
        best_w = w0.copy()
        best_obj = rmsle_log(X_mat @ best_w, y_vec)

        for s0 in starts:
            res = minimize(
                lambda w: rmsle_log(X_mat @ w, y_vec),
                s0,
                method="SLSQP",
                bounds=bounds,
                constraints=(cons,),
                options={"maxiter": 500, "ftol": 1e-12},
            )
            if res.success and res.fun < best_obj:
                best_obj = res.fun
                best_w = res.x

        best_w = np.clip(best_w, 0.0, 1.0)
        return best_w / best_w.sum() if best_w.sum() > 0 else w0

    w_slsqp = _solve_slsqp(oof_log, log_y)
    p_slsqp = np.expm1(np.clip(oof_log @ w_slsqp, log_y.min(), log_y.max())).clip(
        0, HOURS_CAP
    )
    print(
        f"  SLSQP: {root_mean_squared_log_error(y, p_slsqp):.5f} | weights: {np.round(w_slsqp, 4)}"
    )

    # 4. RidgeCV on OOF
    try:
        ridge = RidgeCV(alphas=np.logspace(-4, 4, 25))
        ridge.fit(oof_log, log_y)
        w_ridge = ridge.coef_
        w_ridge = np.where(w_ridge < 0, 0, w_ridge)
        if w_ridge.sum() > 0:
            w_ridge = w_ridge / w_ridge.sum()
        p_ridge = np.expm1(np.clip(oof_log @ w_ridge, log_y.min(), log_y.max())).clip(
            0, HOURS_CAP
        )
        print(
            f"  RidgeCV: {root_mean_squared_log_error(y, p_ridge):.5f} | weights: {np.round(w_ridge, 4)}"
        )
    except Exception as e:
        print(f"  RidgeCV failed: {e}")

    # 5. Top 2 equal
    for top_n in [2, 3]:
        if n_models >= top_n:
            # Select top N by individual score
            indiv_scores = []
            for m_idx, m_name in enumerate(model_names):
                p = np.expm1(np.clip(oof_log[:, m_idx], log_y.min(), log_y.max())).clip(
                    0, HOURS_CAP
                )
                indiv_scores.append((m_idx, root_mean_squared_log_error(y, p)))
            indiv_scores.sort(key=lambda x: x[1])
            top_idx = [idx for idx, _ in indiv_scores[:top_n]]
            w_top = np.zeros(n_models)
            w_top[top_idx] = 1.0 / top_n
            p_top = np.expm1(np.clip(oof_log @ w_top, log_y.min(), log_y.max())).clip(
                0, HOURS_CAP
            )
            top_names = [model_names[i] for i in top_idx]
            print(
                f"  Top-{top_n} equal ({top_names}): {root_mean_squared_log_error(y, p_top):.5f}"
            )

    # 6. Best single model
    best_idx = np.argmin(
        [
            root_mean_squared_log_error(
                y,
                np.expm1(np.clip(oof_log[:, i], log_y.min(), log_y.max())).clip(
                    0, HOURS_CAP
                ),
            )
            for i in range(n_models)
        ]
    )
    best_single = np.expm1(
        np.clip(oof_log[:, best_idx], log_y.min(), log_y.max())
    ).clip(0, HOURS_CAP)
    print(
        f"  Best single ({model_names[best_idx]}): {root_mean_squared_log_error(y, best_single):.5f}"
    )


def main():
    df = pd.read_csv("train.csv")
    X_tree, X_hgb, X_qt, log_y, y = prepare_data(df, seed=1)
    print(f"Data: X_tree={X_tree.shape}, X_hgb={X_hgb.shape}, X_qt={X_qt.shape}")

    # Test original models
    print("\n\n" + "=" * 60)
    print("TESTING ORIGINAL MODELS")
    print("=" * 60)
    oof_orig, names_orig = run_cv(get_models_original, X_tree, X_hgb, X_qt, log_y, y)
    test_blending(oof_orig, y, log_y, names_orig, "Original Models")

    # Test tuned models
    print("\n\n" + "=" * 60)
    print("TESTING TUNED MODELS")
    print("=" * 60)
    oof_tuned, names_tuned = run_cv(get_models_tuned, X_tree, X_hgb, X_qt, log_y, y)
    test_blending(oof_tuned, y, log_y, names_tuned, "Tuned Models")


if __name__ == "__main__":
    main()
