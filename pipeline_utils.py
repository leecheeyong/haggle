import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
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

GROUP_MEDIAN_COLS = ["lines_of_code", "asset_size_mb", "num_source_files", "active_commit_days", "steady_work"]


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

    X["ship_polish"] = (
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

    return X.replace([np.inf, -np.inf], np.nan)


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

        # Group medians by primary_language and hosting_type
        for grp in ["primary_language", "hosting_type"]:
            if grp not in X.columns:
                continue
            for col in GROUP_MEDIAN_COLS:
                if col not in X.columns:
                    continue
                med = X.groupby(grp)[col].median()
                glob = float(X[col].median())
                self.cat_medians_[f"{col}__{grp}"] = med
                self.global_medians_[f"{col}__{grp}"] = glob
                mapped = X[grp].map(med).fillna(glob)
                X[f"{col}_vs_{grp}_median"] = X[col] / (mapped + 1.0)

        cats = X[CAT_COLS].fillna("missing").astype(str)
        cats["cat_x_lang"] = cats["project_category"] + "__" + cats["primary_language"]

        try:
            te_cv = KFold(n_splits=5, shuffle=True, random_state=seed)
            te = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
            X[self.te_cols_] = te.fit_transform(cats[CAT_COLS], y)
            # interaction
            te2 = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
            X["te_cat_x_lang"] = te2.fit_transform(cats[["cat_x_lang"]], y).ravel() if False else te2.fit_transform(pd.DataFrame({"cat_x_lang": cats["cat_x_lang"]}), y).ravel()
        except Exception:
            te = TargetEncoder(target_type="continuous", smooth="auto", cv=5)
            X[self.te_cols_] = te.fit_transform(cats[CAT_COLS], y)
            te2 = TargetEncoder(target_type="continuous", smooth="auto", cv=5)
            X["te_cat_x_lang"] = te2.fit_transform(pd.DataFrame({"cat_x_lang": cats["cat_x_lang"]}), y).ravel()
        self.te_ = te
        self.te2_ = te2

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

        dummies = pd.get_dummies(cats[CAT_COLS], prefix=CAT_COLS).astype(float)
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

        for grp in ["primary_language", "hosting_type"]:
            if grp not in X.columns:
                continue
            for col in GROUP_MEDIAN_COLS:
                key = f"{col}__{grp}"
                if col not in X.columns or key not in self.cat_medians_:
                    continue
                med = self.cat_medians_[key]
                glob = self.global_medians_[key]
                mapped = X[grp].map(med).fillna(glob)
                X[f"{col}_vs_{grp}_median"] = X[col] / (mapped + 1.0)

        cats = X[CAT_COLS].fillna("missing").astype(str)
        # Map unseen test categories to "missing"
        for c in CAT_COLS:
            valid = set(self.cat_dtypes_[c].categories)
            fallback = "missing" if "missing" in valid else sorted(valid)[0]
            cats[c] = np.where(cats[c].isin(valid), cats[c], fallback)
        X[self.te_cols_] = self.te_.transform(cats)
        # interaction
        cats["cat_x_lang"] = cats["project_category"] + "__" + cats["primary_language"]
        X["te_cat_x_lang"] = self.te2_.transform(pd.DataFrame({"cat_x_lang": cats["cat_x_lang"]}))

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

        dummies = pd.get_dummies(cats[CAT_COLS], prefix=CAT_COLS).astype(float)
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
                n_estimators=250,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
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
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed + 77,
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
                SVR(kernel="rbf", C=3.0, epsilon=0.05),
            ),
        ),
    ]
    if HAS_CATBOOST:
        models.append(
            (
                "CatBoost",
                "cboost",
                CatBoostRegressor(
                    iterations=800,
                    learning_rate=0.035,
                    depth=6,
                    l2_leaf_reg=5.0,
                    random_seed=seed,
                    thread_count=2,
                    verbose=0,
                    allow_writing_files=False,
                ),
            ),
        )
        models.append(
            (
                "CatBoost_Depth7",
                "cboost",
                CatBoostRegressor(
                    iterations=1100,
                    learning_rate=0.03,
                    depth=7,
                    l2_leaf_reg=6.0,
                    random_seed=seed + 33,
                    thread_count=2,
                    verbose=0,
                    allow_writing_files=False,
                ),
            ),
        )
    models.append(
        (
            "HistGB_Poisson",
            "hgb_poisson",
            HistGradientBoostingRegressor(
                loss="poisson",
                learning_rate=0.025,
                max_iter=550,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=3.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed + 111,
            ),
        ),
    )
    return models


def learn_blend_weights(oof_log, y_log):
    _, n_models = oof_log.shape
    best_w = np.full(n_models, 1.0 / n_models)
    best_obj = rmsle_log(oof_log @ best_w, y_log)

    starts = [best_w.copy()]
    try:
        w_nnls, _ = nnls(oof_log, y_log)
        if w_nnls.sum() > 0:
            starts.append(w_nnls / w_nnls.sum())
    except Exception:
        pass

    cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n_models
    for w0 in starts:
        res = minimize(
            lambda w: rmsle_log(oof_log @ w, y_log),
            w0,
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
    return best_w, best_obj
