import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, TargetEncoder
from sklearn.metrics import root_mean_squared_log_error, roc_auc_score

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
    True: 1.0, False: 0.0,
    "True": 1.0, "False": 0.0,
    "true": 1.0, "false": 0.0,
    1: 1.0, 0: 0.0,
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


def compute_adversarial_weights(X, y, seed=1):
    """Compute adversarial weights: lower hours = more live-like = higher weight."""
    y = np.asarray(y)
    live_threshold = np.percentile(y, 30)
    is_live_like = (y <= live_threshold).astype(int)

    X_adv = X.copy()
    for c in CAT_COLS:
        if c in X_adv.columns:
            X_adv[c] = X_adv[c].astype('category').cat.codes
    X_adv = X_adv.apply(pd.to_numeric, errors='coerce').fillna(-1)

    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed, n_jobs=2)
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    adv_weights = np.zeros(len(y))

    for tr_idx, va_idx in kf.split(X_adv, is_live_like):
        clf.fit(X_adv.iloc[tr_idx], is_live_like[tr_idx])
        adv_weights[va_idx] = clf.predict_proba(X_adv.iloc[va_idx])[:, 1]

    adv_weights = 0.3 + 0.7 * adv_weights
    return adv_weights


class DualViewPipeline:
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
        self.adv_weights_ = None

    def _raw_cols(self, df):
        return [c for c in df.columns if c not in EXCLUDED_COLS]

    def fit_transform(self, df, y, seed=1, use_adv_weights=True):
        X = add_domain_features(df[self._raw_cols(df)])
        y = np.asarray(y, dtype=float)

        if use_adv_weights:
            self.adv_weights_ = compute_adversarial_weights(X, y, seed=seed)

        if "project_category" in X.columns:
            for col in GROUP_MEDIAN_COLS:
                if col not in X.columns:
                    continue
                med = X.groupby("project_category")[col].median()
                glob = float(X[col].median())
                self.cat_medians_[col] = med
                self.global_medians_[col] = glob
                mapped = X["project_category"].map(med).fillna(glob)
                X[f"{col}_vs_cat_median"] = X[col] / (mapped + 1.0)
                X[f"{col}_resid_cat_median"] = X[col] - mapped

        cats = X[CAT_COLS].fillna("missing").astype(str)
        try:
            te_cv = KFold(n_splits=5, shuffle=True, random_state=seed)
            te = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
            X[self.te_cols_] = te.fit_transform(cats, y)
        except Exception:
            te = TargetEncoder(target_type="continuous", smooth="auto", cv=5)
            X[self.te_cols_] = te.fit_transform(cats, y)
        self.te_ = te

        for c in CAT_COLS:
            self.cat_dtypes_[c] = pd.CategoricalDtype(
                categories=sorted(cats[c].unique())
            )

        num_base = (
            X.drop(columns=CAT_COLS)
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
        )
        self.num_cols_ = [
            c for c in num_base.columns if num_base[c].nunique(dropna=True) > 1
        ]
        X_qt = num_base[self.num_cols_].copy()

        X_hgb = X_qt.copy()
        for c in CAT_COLS:
            X_hgb[c] = cats[c].astype(self.cat_dtypes_[c])

        dummies = pd.get_dummies(cats, prefix=CAT_COLS).astype(float)
        self.dummy_cols_ = dummies.columns.tolist()
        X_all = pd.concat([X_qt, dummies], axis=1)

        selector = RandomForestRegressor(
            n_estimators=80, min_samples_leaf=3, n_jobs=2, random_state=seed
        )
        if self.adv_weights_ is not None:
            selector.fit(X_all.fillna(-1.0), y, sample_weight=self.adv_weights_)
        else:
            selector.fit(X_all.fillna(-1.0), y)
        imp = pd.Series(selector.feature_importances_, index=X_all.columns)
        self.tree_cols_ = [
            c
            for c in imp[imp >= self.imp_threshold].index
            if X_all[c].nunique(dropna=True) > 1
        ]
        X_tree = X_all[self.tree_cols_].fillna(-1.0)

        return X_tree, X_hgb, X_qt

    def transform(self, df):
        X = add_domain_features(df[self._raw_cols(df)])

        if "project_category" in X.columns:
            for col in GROUP_MEDIAN_COLS:
                if col not in X.columns or col not in self.cat_medians_:
                    continue
                med = self.cat_medians_[col]
                glob = self.global_medians_[col]
                mapped = X["project_category"].map(med).fillna(glob)
                X[f"{col}_vs_cat_median"] = X[col] / (mapped + 1.0)
                X[f"{col}_resid_cat_median"] = X[col] - mapped

        cats = X[CAT_COLS].fillna("missing").astype(str)
        for c in CAT_COLS:
            valid = set(self.cat_dtypes_[c].categories)
            fallback = "missing" if "missing" in valid else sorted(valid)[0]
            cats[c] = np.where(cats[c].isin(valid), cats[c], fallback)
        X[self.te_cols_] = self.te_.transform(cats)

        num_base = (
            X.drop(columns=CAT_COLS)
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
        )
        X_qt = num_base.reindex(columns=self.num_cols_, fill_value=np.nan)

        X_hgb = X_qt.copy()
        for c in CAT_COLS:
            X_hgb[c] = cats[c].astype(self.cat_dtypes_[c])

        dummies = pd.get_dummies(cats, prefix=CAT_COLS).astype(float)
        dummies = dummies.reindex(columns=self.dummy_cols_, fill_value=0.0)
        X_all = pd.concat([X_qt, dummies], axis=1)
        X_tree = X_all.reindex(columns=self.tree_cols_, fill_value=0.0).fillna(-1.0)

        return X_tree, X_hgb, X_qt


def get_fold_models(seed):
    models = [
        (
            "ExtraTrees",
            "tree",
            ExtraTreesRegressor(
                n_estimators=300,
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
                learning_rate=0.025,
                max_iter=600,
                max_leaf_nodes=35,
                min_samples_leaf=20,
                max_features=0.7,
                l2_regularization=2.5,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=30,
                random_state=seed,
            ),
        ),
        (
            "HistGB_Deep",
            "hgb",
            HistGradientBoostingRegressor(
                learning_rate=0.015,
                max_iter=700,
                max_leaf_nodes=50,
                min_samples_leaf=12,
                max_features=0.55,
                l2_regularization=1.5,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=30,
                random_state=seed + 77,
            ),
        ),
        (
            "KernelRidge",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                KernelRidge(kernel="laplacian", alpha=0.5, gamma=0.004),
            ),
        ),
        (
            "QuantileReg",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=100,
                    random_state=seed,
                ),
                QuantileRegressor(quantile=0.5, alpha=1.0, solver="highs"),
            ),
        ),
    ]
    return models


def _solve_slsqp(X_mat, y_vec, sample_weight=None):
    _, n_models = X_mat.shape
    w0 = np.full(n_models, 1.0 / n_models)
    starts = list((w0,))
    try:
        if sample_weight is not None:
            sw = np.sqrt(sample_weight)
            w_nnls, _ = nnls(X_mat * sw[:, None], y_vec * sw)
        else:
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


def learn_blend_weights(oof_log, y_log, adv_weights=None, n_boot=40):
    n_rows, n_models = oof_log.shape
    rng = np.random.RandomState(42)
    w_accum = np.zeros(n_models, dtype=float)

    w_full = _solve_slsqp(oof_log, y_log, sample_weight=adv_weights)
    for _ in range(n_boot):
        idx = rng.randint(0, n_rows, size=n_rows)
        w_accum += _solve_slsqp(oof_log[idx], y_log[idx], sample_weight=adv_weights[idx] if adv_weights is not None else None) / n_boot

    best_w = 0.5 * w_full + 0.5 * w_accum
    best_w = np.where(best_w >= 0.01, best_w, 0.0)
    if best_w.sum() > 0:
        best_w = best_w / best_w.sum()
    else:
        best_w = w_full

    return best_w, rmsle_log(oof_log @ best_w, y_log)


def calibrate_predictions(pred_log, y_log, method="isotonic"):
    """Calibrate log-space predictions to reduce systematic bias."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LinearRegression

    if method == "isotonic":
        cal = IsotonicRegression(out_of_bounds="clip")
        cal.fit(pred_log, y_log)
        return cal.predict(pred_log)
    elif method == "linear":
        lr = LinearRegression()
        lr.fit(pred_log.reshape(-1, 1), y_log)
        return lr.predict(pred_log.reshape(-1, 1))
    return pred_log