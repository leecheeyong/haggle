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
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, TargetEncoder
from sklearn.svm import SVR

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except Exception:
    CatBoostRegressor = None
    HAS_CATBOOST = False

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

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
    "project_span_days",
    "num_commits",
    "real_lines_added",
    "non_spike_lines",
    "steady_work",
    "lines_of_code",
    "authentic_loc",
    "num_source_files",
    "meaningful_commits",
    "total_doc_words",
    "asset_size_mb",
    "commits_per_active_day",
    "loc_per_commit",
]

# Keep ff450fc's exact 2 stable group median columns (no noisy framework/language medians)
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

    feats = {}
    feats["empty_cells"] = X.isna().sum(axis=1)
    feats["ship_polish"] = (
        X.get("url_is_live", 0).fillna(0)
        + X.get("has_custom_domain", 0).fillna(0)
        + X.get("has_backend", 0).fillna(0)
        + X.get("has_database", 0).fillna(0)
        + X.get("has_dockerfile", 0).fillna(0)
        + X.get("has_tests", 0).fillna(0)
        + X.get("has_ci_config", 0).fillna(0)
        + X.get("readme_has_install_instructions", 0).fillna(0)
        + X.get("has_license", 0).fillna(0)
    )

    non_merge = (X["num_commits"] - X["num_merge_commits"].fillna(0)).clip(lower=0)
    real_lines_added = X["lines_added_total"] * (1 - X["pct_code_in_first_commit"])
    real_loc = X["lines_of_code"] * (1 - X["pct_code_in_first_commit"])
    total_churn = (
        X["lines_added_total"].fillna(0).clip(lower=0)
        + X["lines_deleted_total"].fillna(0).clip(lower=0)
    )

    feats["non_merge_commits"] = non_merge
    feats["steady_work"] = non_merge * X["median_lines_per_commit"]
    feats["commit_consistency"] = X["median_lines_per_commit"] / (
        X["max_lines_in_one_commit"] + 1
    )
    feats["idle_days"] = (X["project_span_days"] - X["active_commit_days"]).clip(lower=0)
    feats["commits_per_active_day"] = X["num_commits"] / (X["active_commit_days"] + 1)
    feats["active_span_ratio"] = X["active_commit_days"] / (X["project_span_days"] + 1)
    feats["real_lines_added"] = real_lines_added
    feats["non_spike_lines"] = (
        X["lines_added_total"] - X["max_lines_in_one_commit"]
    ).clip(lower=0)
    feats["max_commit_share"] = X["max_lines_in_one_commit"] / (
        X["lines_added_total"] + 1
    )
    feats["meaningful_commits"] = X["num_commits"] * (1 - X["pct_generic_commit_msgs"])
    feats["real_loc"] = real_loc
    feats["exec_loc"] = X["lines_of_code"] * (
        1 - X["comment_line_ratio"].fillna(0).clip(0, 1)
    )
    feats["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1)
    feats["net_code_ratio"] = X["lines_of_code"] / (X["lines_added_total"] + 1)
    feats["sustained_effort"] = np.log1p(X["active_commit_days"].clip(lower=0)) * np.log1p(
        real_lines_added.clip(lower=0)
    )
    feats["churn_effort"] = np.log1p(non_merge) * np.log1p(total_churn)

    feats["total_doc_words"] = X["description_word_count"].fillna(0) + X[
        "readme_word_count"
    ].fillna(0)
    feats["readme_richness"] = (
        X["readme_num_headings"].fillna(0)
        + 2 * X["readme_num_images"].fillna(0)
        + X["readme_num_code_blocks"].fillna(0)
    )
    feats["grind_share"] = X["pct_commits_weekend"].fillna(0) + X[
        "pct_commits_late_night"
    ].fillna(0)

    # Clone / template / AI discounts
    feats["authentic_loc"] = (
        real_loc
        * (1 - 0.5 * X["is_clone_or_tutorial"].fillna(0))
        * (1 - 0.3 * X["is_forked_from_template"].fillna(0))
    )
    feats["ai_loc_ratio"] = X["mentions_ai_api"].fillna(0) * real_loc

    # Repo architecture / refactoring signals
    feats["del_add_ratio"] = X["lines_deleted_total"] / (X["lines_added_total"] + 1)
    feats["loc_per_source_file"] = X["lines_of_code"] / (X["num_source_files"] + 1)
    feats["commits_per_source_file"] = X["num_commits"] / (X["num_source_files"] + 1)
    feats["branches_per_commit"] = X["num_branches"] / (X["num_commits"] + 1)
    feats["issues_per_commit"] = X["num_issues"] / (X["num_commits"] + 1)
    feats["prs_per_commit"] = X["num_pull_requests"] / (X["num_commits"] + 1)
    feats["stars_per_commit"] = X["stars"] / (X["num_commits"] + 1)
    feats["forks_per_commit"] = X["forks"] / (X["num_commits"] + 1)
    feats["commit_authors_per_commit"] = X["num_commit_authors"] / (
        X["num_commits"] + 1
    )

    # Game / custom art effort
    log_asset = np.log1p(X["asset_size_mb"].clip(lower=0))
    feats["game_asset_effort"] = X["uses_game_engine"].fillna(0) * log_asset
    feats["art_asset_effort"] = X["has_custom_art"].fillna(0) * log_asset
    feats["img_asset_effort"] = X["num_image_files"] * log_asset
    feats["audio_asset_effort"] = X["num_audio_files"] * log_asset
    feats["model_asset_effort"] = X["num_3d_model_files"] * log_asset
    feats["font_asset_effort"] = X["num_font_files"] * log_asset

    # Unused continuous signals
    feats["log_deps"] = np.log1p(X["num_dependencies"].clip(lower=0))
    feats["log_pages"] = np.log1p(X["page_weight_kb"].clip(lower=0))
    feats["log_desc_words"] = np.log1p(X["description_word_count"].clip(lower=0))
    feats["pct_primary_lang"] = X["pct_primary_language"].fillna(0)
    feats["log_test_files"] = np.log1p(X["num_test_files"].clip(lower=0))
    feats["log_commit_authors"] = np.log1p(X["num_commit_authors"].clip(lower=0))

    feats["has_git_history"] = (X["num_commits"].fillna(0) > 0).astype(float)
    feats["has_readme"] = (X["readme_word_count"].fillna(0) > 0).astype(float)
    feats["has_live_site"] = X["url_is_live"]

    X = pd.concat((X, pd.DataFrame(feats, index=X.index)), axis=1)

    log_feats = {
        f"log_{col}": np.log1p(X[col].clip(lower=0))
        for col in LOG1P_COLS
        if col in X.columns
    }
    X = pd.concat((X, pd.DataFrame(log_feats, index=X.index)), axis=1)

    return X.replace((np.inf, -np.inf), np.nan).copy()


class DualViewPipeline:
    """Produces 3 leak-free views per fold (true ff450fc design + unseen category fix):
    - X_tree: pruned numeric + top one-hot dummies (filled) for ET
    - X_hgb:  clean numeric + locked native category dtypes for HistGB / CatBoost
    - X_qt:   clean numeric + 4-col target encodings for RidgeQT / MLPQT / SVRQT
    """

    def __init__(self, imp_threshold=0.0008):
        self.imp_threshold = imp_threshold
        self.cat_medians_ = {}
        self.global_medians_ = {}
        self.te_ = None
        self.te_cols_ = [f"te_{c}" for c in CAT_COLS]
        self.cat_dtypes_ = {}
        self.dummy_cols_ = []
        self.num_cols_ = []
        self.tree_cols_ = []

    def _raw_cols(self, df):
        return [c for c in df.columns if c not in EXCLUDED_COLS]

    def fit_transform(self, df, y, seed=1):
        X = add_domain_features(df[self._raw_cols(df)])
        y = np.asarray(y, dtype=float)
        extra = {}

        if "project_category" in X.columns:
            for col in GROUP_MEDIAN_COLS:
                if col not in X.columns:
                    continue
                med = X.groupby("project_category")[col].median()
                glob = float(X[col].median())
                self.cat_medians_[col] = med
                self.global_medians_[col] = glob
                mapped = X["project_category"].map(med).fillna(glob)
                extra[f"{col}_vs_cat_median"] = X[col] / (mapped + 1.0)
                extra[f"{col}_resid_cat_median"] = X[col] - mapped

        cats_raw = X[CAT_COLS].fillna("missing").astype(str)
        try:
            te_cv = KFold(n_splits=5, shuffle=True, random_state=seed)
            te = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
            te_vals = te.fit_transform(cats_raw, y)
        except Exception:
            te = TargetEncoder(target_type="continuous", smooth="auto", cv=5)
            te_vals = te.fit_transform(cats_raw, y)
        self.te_ = te

        for idx, col_name in enumerate(self.te_cols_):
            extra[col_name] = te_vals[:, idx]

        X = pd.concat((X, pd.DataFrame(extra, index=X.index)), axis=1)

        # Include "missing" so unseen Live categories never map to sorted(valid)[0]
        for c in CAT_COLS:
            all_cats = sorted(set(cats_raw[c].unique()) | {"missing"})
            self.cat_dtypes_[c] = pd.CategoricalDtype(categories=all_cats)

        num_base = (
            X.drop(columns=CAT_COLS)
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .replace((np.inf, -np.inf), np.nan)
        )
        self.num_cols_ = [
            c for c in num_base.columns if num_base[c].nunique(dropna=True) > 1
        ]
        X_qt = num_base[self.num_cols_].copy()

        cat_df = pd.DataFrame(
            {c: cats_raw[c].astype(self.cat_dtypes_[c]) for c in CAT_COLS},
            index=X.index,
        )
        X_hgb = pd.concat((X_qt, cat_df), axis=1)

        dummies = pd.get_dummies(cats_raw, prefix=CAT_COLS).astype(float)
        self.dummy_cols_ = dummies.columns.tolist()
        X_all = pd.concat((X_qt, dummies), axis=1)

        selector = RandomForestRegressor(
            n_estimators=80, min_samples_leaf=3, n_jobs=2, random_state=seed
        )
        selector.fit(X_all.fillna(-1.0), y)
        imp = pd.Series(selector.feature_importances_, index=X_all.columns)
        self.tree_cols_ = [
            c
            for c in imp[imp >= self.imp_threshold].index
            if X_all[c].nunique(dropna=True) > 1
        ]
        X_tree = X_all[self.tree_cols_].fillna(-1.0).copy()

        return X_tree, X_hgb, X_qt

    def transform(self, df):
        X = add_domain_features(df[self._raw_cols(df)])
        extra = {}

        if "project_category" in X.columns:
            for col in GROUP_MEDIAN_COLS:
                if col not in X.columns or col not in self.cat_medians_:
                    continue
                med = self.cat_medians_[col]
                glob = self.global_medians_[col]
                mapped = X["project_category"].map(med).fillna(glob)
                extra[f"{col}_vs_cat_median"] = X[col] / (mapped + 1.0)
                extra[f"{col}_resid_cat_median"] = X[col] - mapped

        cats_raw = X[CAT_COLS].fillna("missing").astype(str)
        # Let TargetEncoder map unseen categories to global y mean (not sorted(valid)[0]!)
        te_vals = self.te_.transform(cats_raw)
        for idx, col_name in enumerate(self.te_cols_):
            extra[col_name] = te_vals[:, idx]

        X = pd.concat((X, pd.DataFrame(extra, index=X.index)), axis=1)

        cats_safe = cats_raw.copy()
        for c in CAT_COLS:
            valid = set(self.cat_dtypes_[c].categories)
            cats_safe[c] = np.where(cats_safe[c].isin(valid), cats_safe[c], "missing")

        num_base = (
            X.drop(columns=CAT_COLS)
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .replace((np.inf, -np.inf), np.nan)
        )
        X_qt = num_base.reindex(columns=self.num_cols_, fill_value=np.nan).copy()

        cat_df = pd.DataFrame(
            {c: cats_safe[c].astype(self.cat_dtypes_[c]) for c in CAT_COLS},
            index=X.index,
        )
        X_hgb = pd.concat((X_qt, cat_df), axis=1)

        dummies = pd.get_dummies(cats_safe, prefix=CAT_COLS).astype(float)
        dummies = dummies.reindex(columns=self.dummy_cols_, fill_value=0.0)
        X_all = pd.concat((X_qt, dummies), axis=1)
        X_tree = X_all.reindex(columns=self.tree_cols_, fill_value=0.0).fillna(-1.0).copy()

        return X_tree, X_hgb, X_qt


def get_fold_models(seed):
    models = [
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
            "RidgeQT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                RidgeCV(alphas=np.logspace(-1, 4, 25)),
            ),
        ),
        (
            "HuberQT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                HuberRegressor(alpha=25.0, max_iter=400),
            ),
        ),
        (
            "MLPQT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                MLPRegressor(
                    hidden_layer_sizes=(48, 24),
                    alpha=3.0,
                    learning_rate_init=0.003,
                    max_iter=150,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=seed,
                ),
            ),
        ),
        (
            "SVRQT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                SVR(kernel="rbf", C=1.5, epsilon=0.08),
            ),
        ),
    ]
    if HAS_CATBOOST:
        models.extend(
            (
                (
                    "CatBoost",
                    "cboost",
                    CatBoostRegressor(
                        iterations=850,
                        learning_rate=0.035,
                        depth=6,
                        l2_leaf_reg=5.0,
                        random_seed=seed,
                        thread_count=2,
                        verbose=0,
                        allow_writing_files=False,
                    ),
                ),
                (
                    "CatBoost_D5_Reg",
                    "cboost",
                    CatBoostRegressor(
                        iterations=900,
                        learning_rate=0.032,
                        depth=5,
                        l2_leaf_reg=7.5,
                        bootstrap_type="Bernoulli",
                        subsample=0.80,
                        rsm=0.75,
                        random_seed=seed + 33,
                        thread_count=2,
                        verbose=0,
                        allow_writing_files=False,
                    ),
                ),
            )
        )
    return models


def _solve_slsqp(X_mat, y_vec):
    _, n_models = X_mat.shape
    w0 = np.full(n_models, 1.0 / n_models)
    starts = list((w0,))
    try:
        w_nnls, _ = nnls(X_mat, y_vec)
        if w_nnls.sum() > 0:
            starts.append(w_nnls / w_nnls.sum())
    except Exception:
        pass

    cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n_models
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


def learn_blend_weights(oof_log, y_log, n_boot=40):
    """Bootstrap-bagged convex SLSQP: smooths weights across strong diverse models
    while naturally assigning 0.0000 to weak models (no artificial caps)."""
    n_rows, n_models = oof_log.shape
    rng = np.random.RandomState(42)
    w_accum = np.zeros(n_models, dtype=float)

    # Full-sample SLSQP + 40 bootstrap resamples for out-of-sample stability
    w_full = _solve_slsqp(oof_log, y_log)
    for _ in range(n_boot):
        idx = rng.randint(0, n_rows, size=n_rows)
        w_accum += _solve_slsqp(oof_log[idx], y_log[idx]) / n_boot

    best_w = 0.5 * w_full + 0.5 * w_accum
    best_w = np.where(best_w >= 0.01, best_w, 0.0)
    if best_w.sum() > 0:
        best_w = best_w / best_w.sum()
    else:
        best_w = w_full

    return best_w, rmsle_log(oof_log @ best_w, y_log)
