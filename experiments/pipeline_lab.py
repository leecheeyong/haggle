import json
import os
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
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, TargetEncoder

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    LGBMRegressor = None
    HAS_LGBM = False
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    XGBRegressor = None
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except Exception:
    CatBoostRegressor = None
    HAS_CATBOOST = False

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

LAB = json.loads(os.environ.get("HAGGLE_LAB_CONFIG", "{}"))
DROP_AFTER = set(LAB.get("drop_after", []))
UNSEEN_MISSING = bool(LAB.get("unseen_missing", False))
BASE_MODELS = list(LAB.get("base_models", ["ExtraTrees", "HistGB_Native", "HistGB_Deep", "KernelRidge"]))
EXTRA_MODELS = list(LAB.get("extra_models", []))
SEED_COPIES = int(LAB.get("seed_copies", 1))

HOURS_CAP = 140.7
EXCLUDED_COLS = ("project_id", "hours_spent", "load_time_ms")
CAT_COLS = [
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
]
CAT_COLS = [c for c in CAT_COLS if c not in DROP_AFTER]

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

    # Clone / template / AI discounts
    X["authentic_loc"] = (
        X["real_loc"]
        * (1 - 0.5 * X["is_clone_or_tutorial"].fillna(0))
        * (1 - 0.3 * X["is_forked_from_template"].fillna(0))
    )
    X["ai_loc_ratio"] = X["mentions_ai_api"].fillna(0) * X["real_loc"]

    # Repo architecture / refactoring signals
    X["del_add_ratio"] = X["lines_deleted_total"] / (X["lines_added_total"] + 1)
    X["loc_per_source_file"] = X["lines_of_code"] / (X["num_source_files"] + 1)
    X["commits_per_source_file"] = X["num_commits"] / (X["num_source_files"] + 1)
    X["branches_per_commit"] = X["num_branches"] / (X["num_commits"] + 1)
    X["issues_per_commit"] = X["num_issues"] / (X["num_commits"] + 1)
    X["prs_per_commit"] = X["num_pull_requests"] / (X["num_commits"] + 1)
    X["stars_per_commit"] = X["stars"] / (X["num_commits"] + 1)
    X["forks_per_commit"] = X["forks"] / (X["num_commits"] + 1)
    X["commit_authors_per_commit"] = X["num_commit_authors"] / (X["num_commits"] + 1)

    # Game / custom art effort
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

    # Unused continuous signals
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

    X = X.replace([np.inf, -np.inf], np.nan)
    if DROP_AFTER:
        X = X.drop(columns=[c for c in DROP_AFTER if c in X.columns])
    return X


class DualViewPipeline:
    """Produces 3 leak-free views per fold:
    - X_tree: pruned numeric + top one-hot dummies (filled) for RF / ET
    - X_hgb:  clean numeric + locked native category dtypes for HistGB / CatBoost
    - X_qt:   clean numeric + target encodings for QT / SVR models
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
            cats_seen = set(cats[c].unique())
            if UNSEEN_MISSING:
                cats_seen |= {"missing"}
            self.cat_dtypes_[c] = pd.CategoricalDtype(categories=sorted(cats_seen))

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
        # Map unseen test categories to "missing" (a fitted category) so
        # TargetEncoder and categorical dtypes handle them cleanly.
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


def _base_spec(name, seed):
    if name == "ExtraTrees":
        return (
            "ExtraTrees",
            "tree",
            ExtraTreesRegressor(
                n_estimators=250,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
                random_state=seed,
            ),
        )
    if name == "HistGB_Native":
        return (
            "HistGB_Native",
            "hgb",
            HistGradientBoostingRegressor(
                learning_rate=0.03,
                max_iter=500,
                max_leaf_nodes=31,
                min_samples_leaf=24,
                max_features=0.75,
                l2_regularization=2.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed,
            ),
        )
    if name == "HistGB_Deep":
        return (
            "HistGB_Deep",
            "hgb",
            HistGradientBoostingRegressor(
                learning_rate=0.02,
                max_iter=550,
                max_leaf_nodes=47,
                min_samples_leaf=15,
                max_features=0.6,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed + 77,
            ),
        )
    if name == "KernelRidge":
        return (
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
        )
    raise ValueError(f"unknown base model {name}")


def _extra_spec(spec, seed):
    typ = spec["type"]
    name = spec.get("name", typ)
    params = dict(spec.get("params", {}))
    if typ == "lgbm":
        if not HAS_LGBM:
            return None
        p = dict(
            objective="regression",
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            n_jobs=2,
            random_state=seed,
            verbosity=-1,
        )
        p.update(params)
        return (name, "qt", LGBMRegressor(**p))
    if typ == "xgb":
        if not HAS_XGB:
            return None
        p = dict(
            objective="reg:squarederror",
            n_estimators=700,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=3.0,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
        )
        p.update(params)
        return (name, "qt", XGBRegressor(**p))
    if typ == "catboost":
        if not HAS_CATBOOST:
            return None
        p = dict(
            iterations=850,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=5.0,
            thread_count=2,
            verbose=0,
            allow_writing_files=False,
            random_seed=seed,
        )
        p.update(params)
        return (name, "cboost", CatBoostRegressor(**p))
    if typ == "hgb":
        p = dict(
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
        )
        p.update(params)
        return (name, "hgb", HistGradientBoostingRegressor(**p))
    raise ValueError(f"unknown extra model type {typ}")


def get_fold_models(seed):
    models = []
    for copy_i in range(SEED_COPIES):
        offset = copy_i * 1009
        for name in BASE_MODELS:
            spec = _base_spec(name, seed + offset)
            if copy_i == 0:
                models.append(spec)
            else:
                models.append((f"{name}__s{copy_i}", spec[1], spec[2]))
        for spec in EXTRA_MODELS:
            made = _extra_spec(spec, seed + offset)
            if made is None:
                continue
            if copy_i == 0:
                models.append(made)
            else:
                models.append((f"{made[0]}__s{copy_i}", made[1], made[2]))
    return models


def _rmsle_log(pred_log, y_log):
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


def _solve_convex(oof_log, y_log):
    _, n_models = oof_log.shape
    w0 = np.full(n_models, 1.0 / n_models)
    starts = [w0.copy()]
    try:
        w_nnls, _ = nnls(oof_log, y_log)
        if w_nnls.sum() > 0:
            starts.append(w_nnls / w_nnls.sum())
    except Exception:
        pass
    cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n_models
    best_w = w0.copy()
    best_obj = _rmsle_log(oof_log @ best_w, y_log)
    for s0 in starts:
        res = minimize(
            lambda w: _rmsle_log(oof_log @ w, y_log),
            s0,
            method="SLSQP",
            bounds=bounds,
            constraints=[cons],
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if res.success and res.fun < best_obj:
            best_obj = res.fun
            best_w = res.x
    best_w = np.clip(best_w, 0.0, 1.0)
    if best_w.sum() > 0:
        best_w = best_w / best_w.sum()
    return best_w, _rmsle_log(oof_log @ best_w, y_log)


def learn_blend_weights(oof_log, y_log):
    mode = LAB.get("blend", "equal")
    if mode == "convex":
        return _solve_convex(oof_log, y_log)
    n_models = oof_log.shape[1]
    w = np.full(n_models, 1.0 / n_models)
    return w, _rmsle_log(oof_log @ w, y_log)
