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
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler, TargetEncoder
from sklearn.svm import SVR

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except Exception:
    CatBoostRegressor = None
    HAS_CATBOOST = False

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
    "lines_added_total",
    "lines_deleted_total",
    "real_lines_added",
    "non_spike_lines",
    "steady_work",
    "lines_of_code",
    "authentic_loc",
    "num_source_files",
    "meaningful_commits",
    "total_doc_words",
    "asset_size_mb",
    "total_media_files",
    "commits_per_active_day",
    "loc_per_commit",
    "lines_per_followup_commit",
]

GROUP_MEDIAN_COLS = [
    "lines_of_code",
    "asset_size_mb",
    "num_source_files",
    "active_commit_days",
    "steady_work",
]


def rmsle_log(pred_log, y_log):
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


def make_y_bins(y_log, n_bins=20):
    return pd.qcut(y_log, q=n_bins, labels=False, duplicates="drop")


def predict_single_model(view_type, model, X_views):
    """Shared prediction helper used identically by train.py and predict.py."""
    X_tree, X_hgb, X_qt = X_views
    if view_type == "tree":
        return model.predict(X_tree.to_numpy())
    elif view_type == "hgb":
        return model.predict(X_hgb)
    elif view_type == "hgb_poisson":
        if getattr(model, "loss", "") == "gamma":
            return np.log(np.clip(model.predict(X_hgb), 1.0, None))
        return np.log1p(np.clip(model.predict(X_hgb), 0.0, None))
    elif view_type == "cboost":
        return model.predict(X_hgb)
    else:
        return model.predict(X_qt.to_numpy())


def fit_and_predict_model(view_type, model, Xtr_views, y_tr, Xva_views=None):
    """Shared fit + predict helper across all view types."""
    Xtr_tree, Xtr_hgb, Xtr_qt = Xtr_views
    if view_type == "tree":
        model.fit(Xtr_tree.to_numpy(), y_tr)
    elif view_type == "hgb":
        model.fit(Xtr_hgb, y_tr)
    elif view_type == "hgb_poisson":
        if getattr(model, "loss", "") == "gamma":
            # Fit Gamma on strictly positive (hours + 1.0) >= 1.0
            model.fit(Xtr_hgb, np.expm1(y_tr) + 1.0)
        else:
            model.fit(Xtr_hgb, np.clip(np.expm1(y_tr), 1e-3, None))
    elif view_type == "cboost":
        model.fit(Xtr_hgb, y_tr, cat_features=CAT_COLS, verbose=False)
    else:
        model.fit(Xtr_qt.to_numpy(), y_tr)

    if Xva_views is None:
        return None
    return predict_single_model(view_type, model, Xva_views)


def add_domain_features(X):
    X = X.copy()
    raw_empty = X.isna().sum(axis=1)

    for c in BOOL_COLS:
        if c in X.columns:
            X[c] = X[c].map(BOOL_MAP)
    for c, m in ORDINAL_MAPS.items():
        if c in X.columns:
            X[c] = X[c].map(m)

    feats = {}
    feats["raw_empty_cells"] = raw_empty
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
    feats["complexity_score"] = (
        X.get("has_backend", 0).fillna(0)
        + X.get("has_database", 0).fillna(0)
        + X.get("is_multiplayer", 0).fillna(0)
        + X.get("uses_game_engine", 0).fillna(0)
        + X.get("has_dockerfile", 0).fillna(0)
        + X.get("has_ci_config", 0).fillna(0)
        + X.get("has_tests", 0).fillna(0)
    )

    non_merge = (X["num_commits"] - X["num_merge_commits"].fillna(0)).clip(lower=0)
    feats["non_merge_commits"] = non_merge
    feats["steady_work"] = non_merge * X["median_lines_per_commit"]
    feats["commit_consistency"] = X["median_lines_per_commit"] / (
        X["max_lines_in_one_commit"] + 1.0
    )
    feats["idle_days"] = (X["project_span_days"] - X["active_commit_days"]).clip(lower=0)
    feats["commits_per_active_day"] = X["num_commits"] / (X["active_commit_days"] + 1.0)
    feats["active_span_ratio"] = X["active_commit_days"] / (X["project_span_days"] + 1.0)

    first_pct = X["pct_code_in_first_commit"]
    first_pct_clean = first_pct.fillna(0).clip(0.0, 1.0)
    real_lines_added = X["lines_added_total"] * (1.0 - first_pct)
    real_loc = X["lines_of_code"] * (1.0 - first_pct)

    feats["real_lines_added"] = real_lines_added
    feats["non_spike_lines"] = (
        X["lines_added_total"] - X["max_lines_in_one_commit"]
    ).clip(lower=0)
    feats["max_commit_share"] = X["max_lines_in_one_commit"] / (
        X["lines_added_total"] + 1.0
    )
    feats["meaningful_commits"] = X["num_commits"] * (
        1.0 - X["pct_generic_commit_msgs"]
    )
    feats["real_loc"] = real_loc
    feats["exec_loc"] = X["lines_of_code"] * (
        1.0 - X["comment_line_ratio"].fillna(0).clip(0.0, 1.0)
    )
    feats["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1.0)
    feats["net_code_ratio"] = X["lines_of_code"] / (X["lines_added_total"] + 1.0)
    feats["sustained_effort"] = np.log1p(X["active_commit_days"].clip(lower=0)) * np.log1p(
        real_lines_added.clip(lower=0)
    )

    total_churn = (
        X["lines_added_total"].fillna(0).clip(lower=0)
        + X["lines_deleted_total"].fillna(0).clip(lower=0)
    )
    feats["churn_effort"] = np.log1p(non_merge.clip(lower=0)) * np.log1p(total_churn)
    feats["rewrite_ratio"] = X["lines_deleted_total"].clip(lower=0) / (
        X["lines_of_code"].clip(lower=0) + 1.0
    )
    feats["lines_per_followup_commit"] = real_lines_added.clip(lower=0) / (
        (X["num_commits"].fillna(0) - 1.0).clip(lower=0) + 1.0
    )
    feats["is_single_commit_dump"] = (
        (X["num_commits"].fillna(0) <= 1) | (first_pct_clean > 0.90)
    ).astype(float)

    feats["total_doc_words"] = X["description_word_count"].fillna(0) + X[
        "readme_word_count"
    ].fillna(0)
    feats["readme_richness"] = (
        X["readme_num_headings"].fillna(0)
        + 2.0 * X["readme_num_images"].fillna(0)
        + X["readme_num_code_blocks"].fillna(0)
    )
    feats["grind_share"] = X["pct_commits_weekend"].fillna(0) + X[
        "pct_commits_late_night"
    ].fillna(0)

    feats["authentic_loc"] = (
        real_loc
        * (1.0 - 0.5 * X["is_clone_or_tutorial"].fillna(0))
        * (1.0 - 0.3 * X["is_forked_from_template"].fillna(0))
    )
    feats["ai_loc_ratio"] = X["mentions_ai_api"].fillna(0) * real_loc

    feats["del_add_ratio"] = X["lines_deleted_total"] / (X["lines_added_total"] + 1.0)
    feats["loc_per_source_file"] = X["lines_of_code"] / (X["num_source_files"] + 1.0)
    feats["commits_per_source_file"] = X["num_commits"] / (X["num_source_files"] + 1.0)
    feats["branches_per_commit"] = X["num_branches"] / (X["num_commits"] + 1.0)
    feats["issues_per_commit"] = X["num_issues"] / (X["num_commits"] + 1.0)
    feats["prs_per_commit"] = X["num_pull_requests"] / (X["num_commits"] + 1.0)
    feats["stars_per_commit"] = X["stars"] / (X["num_commits"] + 1.0)
    feats["forks_per_commit"] = X["forks"] / (X["num_commits"] + 1.0)
    feats["commit_authors_per_commit"] = X["num_commit_authors"] / (
        X["num_commits"] + 1.0
    )
    feats["commits_per_author"] = X["num_commits"] / (
        X["num_commit_authors"].fillna(1.0).clip(lower=1.0)
    )

    log_asset_mb = np.log1p(X["asset_size_mb"].clip(lower=0))
    feats["game_asset_effort"] = X["uses_game_engine"].fillna(0) * log_asset_mb
    feats["art_asset_effort"] = X["has_custom_art"].fillna(0) * log_asset_mb
    feats["img_asset_effort"] = X["num_image_files"] * log_asset_mb
    feats["audio_asset_effort"] = X["num_audio_files"] * log_asset_mb
    feats["model_asset_effort"] = X["num_3d_model_files"] * log_asset_mb
    feats["font_asset_effort"] = X["num_font_files"] * log_asset_mb
    feats["total_media_files"] = (
        X["num_image_files"].fillna(0).clip(lower=0)
        + X["num_audio_files"].fillna(0).clip(lower=0)
        + X["num_3d_model_files"].fillna(0).clip(lower=0)
        + X["num_font_files"].fillna(0).clip(lower=0)
    )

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
    """Produces 3 leak-free views per fold:
    - X_tree: RF-pruned numeric + one-hot dummies for ExtraTrees
    - X_hgb:  clean numeric + locked native category dtypes for GBDTs / CatBoost
    - X_qt:   clean numeric + multi-split OOF target & frequency encodings for SVR / MLP / Ridge
    """

    def __init__(self, imp_threshold=0.0008):
        self.imp_threshold = imp_threshold
        self.cat_medians_ = {}
        self.global_medians_ = {}
        self.freq_maps_ = {}
        self.te_ = None
        self.te2_ = None
        self.te_cols_ = [f"te_{c}" for c in CAT_COLS]
        self.te_inter_cols_ = ["te_cat_x_lang", "te_cat_x_fw"]
        self.cat_dtypes_ = {}
        self.dummy_cols_ = []
        self.num_cols_ = []
        self.tree_cols_ = []

    def _raw_cols(self, df):
        return [c for c in df.columns if c not in EXCLUDED_COLS]

    @staticmethod
    def _build_inter_df(cats_raw):
        return pd.DataFrame(
            {
                "cat_x_lang": cats_raw["project_category"] + "__" + cats_raw["primary_language"],
                "cat_x_fw": cats_raw["project_category"] + "__" + cats_raw["framework"],
            },
            index=cats_raw.index,
        )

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
                extra[f"log_{col}_vs_cat_med"] = np.log1p(X[col].clip(lower=0)) - np.log1p(
                    mapped.clip(lower=0)
                )

        for grp in ("primary_language", "hosting_type", "framework"):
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
                extra[f"{col}_vs_{grp}_median"] = X[col] / (mapped + 1.0)

        cats_raw = X[CAT_COLS].fillna("missing").astype(str)
        for c in CAT_COLS:
            fmap = cats_raw[c].value_counts(normalize=True)
            self.freq_maps_[c] = fmap
            extra[f"freq_{c}"] = cats_raw[c].map(fmap).fillna(0.0)

        inter_df = self._build_inter_df(cats_raw)

        te_accum = np.zeros((len(X), len(CAT_COLS)), dtype=float)
        te2_accum = np.zeros((len(X), len(self.te_inter_cols_)), dtype=float)
        te_seeds = (seed, seed + 17, seed + 31)

        te_final = None
        te2_final = None
        for s_te in te_seeds:
            try:
                y_bins = make_y_bins(y, n_bins=15)
                skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=s_te)
                splits = list(skf.split(cats_raw, y_bins))
                te = TargetEncoder(target_type="continuous", smooth="auto", cv=splits)
                te2 = TargetEncoder(target_type="continuous", smooth="auto", cv=splits)
            except Exception:
                te_cv = KFold(n_splits=10, shuffle=True, random_state=s_te)
                te = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
                te2 = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)

            te_accum += te.fit_transform(cats_raw, y) / len(te_seeds)
            te2_accum += te2.fit_transform(inter_df, y) / len(te_seeds)
            te_final = te
            te2_final = te2

        self.te_ = te_final
        self.te2_ = te2_final

        for idx, col_name in enumerate(self.te_cols_):
            extra[col_name] = te_accum[:, idx]
        for idx, col_name in enumerate(self.te_inter_cols_):
            extra[col_name] = te2_accum[:, idx]

        X = pd.concat((X, pd.DataFrame(extra, index=X.index)), axis=1)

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
            n_estimators=90, min_samples_leaf=3, n_jobs=2, random_state=seed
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
                extra[f"log_{col}_vs_cat_med"] = np.log1p(X[col].clip(lower=0)) - np.log1p(
                    mapped.clip(lower=0)
                )

        for grp in ("primary_language", "hosting_type", "framework"):
            if grp not in X.columns:
                continue
            for col in GROUP_MEDIAN_COLS:
                key = f"{col}__{grp}"
                if col not in X.columns or key not in self.cat_medians_:
                    continue
                med = self.cat_medians_[key]
                glob = self.global_medians_[key]
                mapped = X[grp].map(med).fillna(glob)
                extra[f"{col}_vs_{grp}_median"] = X[col] / (mapped + 1.0)

        cats_raw = X[CAT_COLS].fillna("missing").astype(str)
        for c in CAT_COLS:
            extra[f"freq_{c}"] = cats_raw[c].map(self.freq_maps_[c]).fillna(0.0)

        te_vals = self.te_.transform(cats_raw)
        inter_df = self._build_inter_df(cats_raw)
        te2_vals = self.te2_.transform(inter_df)

        for idx, col_name in enumerate(self.te_cols_):
            extra[col_name] = te_vals[:, idx]
        for idx, col_name in enumerate(self.te_inter_cols_):
            extra[col_name] = te2_vals[:, idx]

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
                n_estimators=260,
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
                loss="squared_error",
                learning_rate=0.02,
                max_iter=600,
                max_leaf_nodes=47,
                min_samples_leaf=15,
                max_features=0.60,
                l2_regularization=1.2,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=28,
                random_state=seed + 77,
            ),
        ),
        (
            "HistGB_ColSub",
            "hgb",
            HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.022,
                max_iter=600,
                max_leaf_nodes=27,
                min_samples_leaf=22,
                max_features=0.42,
                l2_regularization=3.5,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=28,
                random_state=seed + 177,
            ),
        ),
        (
            "HistGB_MAE",
            "hgb",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.025,
                max_iter=550,
                max_leaf_nodes=31,
                min_samples_leaf=18,
                max_features=0.55,
                l2_regularization=2.0,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed + 277,
            ),
        ),
        (
            "SVR_QT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=200,
                    random_state=seed,
                ),
                StandardScaler(),
                SVR(kernel="rbf", C=2.0, epsilon=0.05),
            ),
        ),
        (
            "MLP_QT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=200,
                    random_state=seed,
                ),
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(96, 48),
                    activation="relu",
                    alpha=3.0,
                    learning_rate_init=1e-3,
                    batch_size=64,
                    max_iter=250,
                    early_stopping=True,
                    validation_fraction=0.12,
                    n_iter_no_change=18,
                    random_state=seed + 19,
                ),
            ),
        ),
        (
            "Ridge_QT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=200,
                    random_state=seed,
                ),
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-1, 4, 50)),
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
                        iterations=1000,
                        learning_rate=0.032,
                        depth=6,
                        l2_leaf_reg=5.0,
                        bootstrap_type="Bernoulli",
                        subsample=0.85,
                        rsm=0.80,
                        random_seed=seed,
                        thread_count=2,
                        verbose=0,
                        allow_writing_files=False,
                    ),
                ),
                (
                    "CatBoost_Sym5",
                    "cboost",
                    CatBoostRegressor(
                        iterations=1100,
                        learning_rate=0.032,
                        depth=5,
                        l2_leaf_reg=3.5,
                        bootstrap_type="Bernoulli",
                        subsample=0.82,
                        rsm=0.75,
                        random_strength=1.5,
                        random_seed=seed + 33,
                        thread_count=2,
                        verbose=0,
                        allow_writing_files=False,
                    ),
                ),
            )
        )

    if HAS_LGBM:
        models.extend(
            (
                (
                    "LightGBM",
                    "hgb",
                    LGBMRegressor(
                        n_estimators=550,
                        learning_rate=0.022,
                        num_leaves=31,
                        min_child_samples=20,
                        subsample=0.80,
                        subsample_freq=1,
                        colsample_bytree=0.58,
                        reg_alpha=0.5,
                        reg_lambda=3.0,
                        n_jobs=2,
                        random_state=seed + 55,
                        verbose=-1,
                    ),
                ),
                (
                    "LightGBM_Extra",
                    "hgb",
                    LGBMRegressor(
                        n_estimators=600,
                        learning_rate=0.022,
                        num_leaves=25,
                        min_child_samples=22,
                        extra_trees=True,
                        subsample=0.80,
                        subsample_freq=1,
                        colsample_bytree=0.50,
                        reg_alpha=1.0,
                        reg_lambda=4.0,
                        n_jobs=2,
                        random_state=seed + 155,
                        verbose=-1,
                    ),
                ),
            )
        )

    if HAS_XGB:
        models.append(
            (
                "XGBoost",
                "hgb",
                XGBRegressor(
                    n_estimators=550,
                    learning_rate=0.022,
                    max_depth=6,
                    min_child_weight=12,
                    subsample=0.80,
                    colsample_bytree=0.55,
                    reg_alpha=0.5,
                    reg_lambda=4.0,
                    tree_method="hist",
                    enable_categorical=True,
                    n_jobs=2,
                    random_state=seed + 99,
                    verbosity=0,
                ),
            )
        )

    models.extend(
        (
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
                    categorical_features="from_dtype",
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=25,
                    random_state=seed + 111,
                ),
            ),
            (
                "HistGB_Gamma",
                "hgb_poisson",
                HistGradientBoostingRegressor(
                    loss="gamma",
                    learning_rate=0.025,
                    max_iter=550,
                    max_leaf_nodes=31,
                    min_samples_leaf=20,
                    l2_regularization=3.0,
                    categorical_features="from_dtype",
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=25,
                    random_state=seed + 222,
                ),
            ),
        )
    )
    return models


def _fit_slsqp_weights(X_mat, y_vec, low_clip, high_clip):
    _, n_models = X_mat.shape
    w_init = np.full(n_models, 1.0 / n_models)
    starts = list((w_init,))

    try:
        w_nnls, _ = nnls(X_mat, y_vec)
        if w_nnls.sum() > 0:
            starts.append(w_nnls / w_nnls.sum())
    except Exception:
        pass

    indiv = np.array(
        [rmsle_log(np.clip(X_mat[:, i], low_clip, high_clip), y_vec) for i in range(n_models)]
    )
    inv_w = 1.0 / np.maximum(indiv**4, 1e-8)
    starts.append(inv_w / inv_w.sum())

    cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n_models
    best_w = w_init.copy()
    best_loss = rmsle_log(np.clip(X_mat @ best_w, low_clip, high_clip), y_vec)

    for w0 in starts:
        res = minimize(
            lambda w: rmsle_log(np.clip(X_mat @ w, low_clip, high_clip), y_vec),
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=(cons,),
            options={"maxiter": 600, "ftol": 1e-12},
        )
        if res.success and res.fun < best_loss:
            best_loss = res.fun
            best_w = res.x

    best_w = np.clip(best_w, 0.0, 1.0)
    return best_w / best_w.sum() if best_w.sum() > 0 else w_init


def learn_blend_weights(oof_log, y_log):
    """Nested-CV optimizer combining SLSQP weights + Top-K Equal Model Average."""
    n_samples, n_models = oof_log.shape
    low_clip = float(y_log.min())
    high_clip = float(min(y_log.max(), np.log1p(HOURS_CAP)))

    indiv_scores = np.array(
        [rmsle_log(np.clip(oof_log[:, i], low_clip, high_clip), y_log) for i in range(n_models)]
    )
    top_k = min(6, n_models)
    top_idx = np.argsort(indiv_scores)[:top_k]
    w_topk_avg = np.zeros(n_models)
    w_topk_avg[top_idx] = 1.0 / top_k

    kf_meta = KFold(n_splits=10, shuffle=True, random_state=42)
    shrink_grid = (0.0, 0.08, 0.15, 0.22, 0.30, 0.40, 0.50)
    nested_preds = {s: np.zeros(n_samples) for s in shrink_grid}

    for m_tr, m_va in kf_meta.split(oof_log):
        X_m_tr, y_m_tr = oof_log[m_tr], y_log[m_tr]
        X_m_va = oof_log[m_va]
        w_fold_slsqp = _fit_slsqp_weights(X_m_tr, y_m_tr, low_clip, high_clip)

        f_indiv = np.array(
            [rmsle_log(np.clip(X_m_tr[:, i], low_clip, high_clip), y_m_tr) for i in range(n_models)]
        )
        f_top = np.argsort(f_indiv)[:top_k]
        w_fold_eq = np.zeros(n_models)
        w_fold_eq[f_top] = 1.0 / top_k

        for s in shrink_grid:
            w_cand = (1.0 - s) * w_fold_slsqp + s * w_fold_eq
            nested_preds[s][m_va] = np.clip(X_m_va @ w_cand, low_clip, high_clip)

    best_shrink = min(shrink_grid, key=lambda s: rmsle_log(nested_preds[s], y_log))

    w_full_slsqp = _fit_slsqp_weights(oof_log, y_log, low_clip, high_clip)
    best_w = (1.0 - best_shrink) * w_full_slsqp + best_shrink * w_topk_avg
    best_w = np.where(best_w >= 0.008, best_w, 0.0)
    best_w = best_w / best_w.sum() if best_w.sum() > 0 else w_topk_avg

    print("\n--- Ensemble Averaging Diagnostics ---")
    print(f"  Best Single Model OOF         : {indiv_scores.min():.5f}")
    print(
        f"  Top-{top_k} Equal Average OOF       : "
        f"{rmsle_log(np.clip(oof_log @ w_topk_avg, low_clip, high_clip), y_log):.5f}"
    )
    print(f"  Nested-CV Optimal Shrinkage   : {best_shrink:.2f} toward Top-{top_k} Average")
    final_obj = rmsle_log(np.clip(oof_log @ best_w, low_clip, high_clip), y_log)
    return best_w, final_obj


def _build_meta_features(pred_mat, weights):
    active_mask = weights > 1e-6
    mat_act = pred_mat[:, active_mask]
    base = pred_mat @ weights
    if mat_act.shape[-1] >= 2:
        row_std = np.std(mat_act, axis=1)
        row_span = np.max(mat_act, axis=1) - np.min(mat_act, axis=1)
    else:
        row_std = np.zeros_like(base)
        row_span = np.zeros_like(base)
    return base, np.column_stack((base, base**2, row_std, row_span))


def fit_meta_calibrator(oof_log, weights, y_log):
    """Fits a guarded out-of-fold Ridge calibrator on (blend, blend^2, std, span).
    Activates ONLY if nested 10-Fold CV strictly beats the raw blend.
    """
    low_clip = float(y_log.min())
    high_clip = float(min(y_log.max(), np.log1p(HOURS_CAP)))
    base_oof, X_meta = _build_meta_features(oof_log, weights)
    base_score = rmsle_log(np.clip(base_oof, low_clip, high_clip), y_log)

    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=7)
    y_bins = make_y_bins(y_log, n_bins=15)
    oof_cal = np.zeros_like(y_log)

    for tr_i, va_i in kf.split(X_meta, y_bins):
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 30)))
        reg.fit(X_meta[tr_i], y_log[tr_i])
        raw_p = reg.predict(X_meta[va_i])
        oof_cal[va_i] = np.clip(raw_p, base_oof[va_i] - 0.25, base_oof[va_i] + 0.25)

    mix_grid = (0.0, 0.25, 0.50, 0.75, 1.0)
    best_mix = 0.0
    best_score = base_score
    for m in mix_grid:
        cand = np.clip((1.0 - m) * base_oof + m * oof_cal, low_clip, high_clip)
        sc = rmsle_log(cand, y_log)
        if sc < best_score - 5e-5:
            best_score = sc
            best_mix = m

    if best_mix == 0.0:
        return {"enabled": False, "mix": 0.0, "model": None}, base_oof

    final_reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 30)))
    final_reg.fit(X_meta, y_log)
    cal_info = {"enabled": True, "mix": float(best_mix), "model": final_reg}
    final_oof = (1.0 - best_mix) * base_oof + best_mix * oof_cal
    print(
        f"  Meta-Calibrator Activated     : mix={best_mix:.2f} "
        f"(OOF {base_score:.5f} -> {best_score:.5f})"
    )
    return cal_info, final_oof


def apply_meta_calibrator(cal_info, pred_mat, weights):
    base, X_meta = _build_meta_features(pred_mat, weights)
    if not cal_info or not cal_info.get("enabled"):
        return base
    mix = cal_info["mix"]
    raw_cal = cal_info["model"].predict(X_meta)
    safe_cal = np.clip(raw_cal, base - 0.25, base + 0.25)
    return (1.0 - mix) * base + mix * safe_cal
