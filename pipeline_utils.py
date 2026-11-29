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
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    QuantileTransformer,
    StandardScaler,
    TargetEncoder,
)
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


def clip_std(x):
    return np.clip(x, -4.0, 4.0)


def rmsle_log(pred_log, y_log):
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


def make_y_bins(y_log, n_bins=20):
    return pd.qcut(y_log, q=n_bins, labels=False, duplicates="drop")


def predict_single_model(view_type, model, X_views, low_clip=None, high_clip=None):
    X_tree, X_hgb, X_qt = X_views
    if view_type == "tree":
        p = model.predict(X_tree.to_numpy())
    elif view_type in ("hgb", "cboost"):
        p = model.predict(X_hgb)
    elif view_type == "hgb_poisson":
        p = np.log1p(np.clip(model.predict(X_hgb), 0.0, None))
    else:
        p = model.predict(X_qt.to_numpy())

    p = np.asarray(p, dtype=float)
    if low_clip is not None and high_clip is not None:
        p = np.clip(p, low_clip, high_clip)
    return p


def fit_and_predict_model(view_type, model, Xtr_views, y_tr, Xva_views=None):
    Xtr_tree, Xtr_hgb, Xtr_qt = Xtr_views
    if view_type == "tree":
        model.fit(Xtr_tree.to_numpy(), y_tr)
    elif view_type == "hgb":
        model.fit(Xtr_hgb, y_tr)
    elif view_type == "hgb_poisson":
        model.fit(Xtr_hgb, np.clip(np.expm1(y_tr), 1e-3, None))
    elif view_type == "cboost":
        cat_cols = [
            c
            for c in Xtr_hgb.columns
            if isinstance(Xtr_hgb[c].dtype, pd.CategoricalDtype)
        ]
        model.fit(Xtr_hgb, y_tr, cat_features=cat_cols, verbose=False)
    else:
        model.fit(Xtr_qt.to_numpy(), y_tr)

    if Xva_views is None:
        return None
    return predict_single_model(
        view_type, model, Xva_views, float(np.min(y_tr)), float(np.max(y_tr))
    )


def _col(X, name, default=0.0):
    if name in X.columns:
        return pd.to_numeric(X[name], errors="coerce")
    return pd.Series(default, index=X.index, dtype=float)


def add_domain_features(X):
    X = X.copy()
    raw_empty = X.isna().sum(axis=1).astype(float)

    for c in BOOL_COLS:
        if c in X.columns:
            X[c] = X[c].map(BOOL_MAP)
    for c, m in ORDINAL_MAPS.items():
        if c in X.columns:
            X[c] = X[c].map(m)

    feats = {
        "raw_empty_cells": raw_empty,
        "empty_cells": X.isna().sum(axis=1).astype(float),
    }

    if {"num_commits", "lines_of_code", "active_commit_days"}.issubset(X.columns):
        num_commits = _col(X, "num_commits")
        num_merge = _col(X, "num_merge_commits").fillna(0.0)
        med_lpc = _col(X, "median_lines_per_commit")
        max_lpc = _col(X, "max_lines_in_one_commit")
        span_days = _col(X, "project_span_days")
        active_days = _col(X, "active_commit_days")
        lines_add = _col(X, "lines_added_total")
        lines_del = _col(X, "lines_deleted_total")
        loc = _col(X, "lines_of_code")
        first_pct = _col(X, "pct_code_in_first_commit")
        first_pct_clean = first_pct.fillna(0.0).clip(0.0, 1.0)
        gen_msgs = _col(X, "pct_generic_commit_msgs")
        comment_r = _col(X, "comment_line_ratio").fillna(0.0).clip(0.0, 1.0)
        src_files = _col(X, "num_source_files")
        asset_mb = _col(X, "asset_size_mb")

        feats["ship_polish"] = sum(
            _col(X, c).fillna(0.0)
            for c in (
                "url_is_live",
                "has_custom_domain",
                "has_backend",
                "has_database",
                "has_dockerfile",
                "has_tests",
                "has_ci_config",
                "readme_has_install_instructions",
                "has_license",
            )
        )
        feats["complexity_score"] = sum(
            _col(X, c).fillna(0.0)
            for c in (
                "has_backend",
                "has_database",
                "is_multiplayer",
                "uses_game_engine",
                "has_dockerfile",
                "has_ci_config",
                "has_tests",
            )
        )

        non_merge = (num_commits - num_merge).clip(lower=0.0)
        real_lines_added = lines_add * (1.0 - first_pct_clean)
        real_loc = loc * (1.0 - first_pct_clean)
        total_churn = (
            lines_add.fillna(0.0).clip(lower=0.0)
            + lines_del.fillna(0.0).clip(lower=0.0)
        )
        meaningful_commits = num_commits * (1.0 - gen_msgs.fillna(0.0).clip(0.0, 1.0))

        feats["non_merge_commits"] = non_merge
        feats["steady_work"] = non_merge * med_lpc
        feats["commit_consistency"] = med_lpc / (max_lpc + 1.0)
        feats["idle_days"] = (span_days - active_days).clip(lower=0.0)
        feats["commits_per_active_day"] = num_commits / (active_days + 1.0)
        feats["active_span_ratio"] = active_days / (span_days + 1.0)
        feats["real_lines_added"] = real_lines_added
        feats["non_spike_lines"] = (lines_add - max_lpc).clip(lower=0.0)
        feats["max_commit_share"] = max_lpc / (lines_add + 1.0)
        feats["meaningful_commits"] = meaningful_commits
        feats["real_loc"] = real_loc
        feats["exec_loc"] = loc * (1.0 - comment_r)
        feats["loc_per_commit"] = loc / (num_commits + 1.0)
        feats["net_code_ratio"] = loc / (lines_add + 1.0)
        feats["sustained_effort"] = np.log1p(active_days.clip(lower=0.0)) * np.log1p(
            real_lines_added.clip(lower=0.0)
        )
        feats["churn_effort"] = np.log1p(non_merge) * np.log1p(total_churn)
        feats["rewrite_ratio"] = lines_del.clip(lower=0.0) / (loc.clip(lower=0.0) + 1.0)
        feats["lines_per_followup_commit"] = real_lines_added.clip(lower=0.0) / (
            (num_commits.fillna(0.0) - 1.0).clip(lower=0.0) + 1.0
        )
        feats["is_single_commit_dump"] = (
            (num_commits.fillna(0.0) <= 1.0) | (first_pct_clean > 0.90)
        ).astype(float)

        authentic_loc = (
            real_loc
            * (1.0 - 0.5 * _col(X, "is_clone_or_tutorial").fillna(0.0))
            * (1.0 - 0.3 * _col(X, "is_forked_from_template").fillna(0.0))
        )
        feats["authentic_loc"] = authentic_loc
        feats["ai_loc_ratio"] = _col(X, "mentions_ai_api").fillna(0.0) * real_loc

        # Bounded log-velocity & power-law effort composites
        feats["code_speed_log_ratio"] = np.clip(
            np.log1p(authentic_loc.fillna(0.0).clip(lower=0.0))
            - np.log1p(active_days.fillna(0.0).clip(lower=0.0)),
            -5.0,
            12.0,
        )
        feats["cocomo_effort_idx"] = (
            0.45 * np.log1p(authentic_loc.fillna(0.0).clip(lower=0.0))
            + 0.35 * np.log1p(active_days.fillna(0.0).clip(lower=0.0))
            + 0.20 * np.log1p(meaningful_commits.fillna(0.0).clip(lower=0.0))
        )

        total_doc_words = _col(X, "description_word_count").fillna(0.0) + _col(
            X, "readme_word_count"
        ).fillna(0.0)
        feats["total_doc_words"] = total_doc_words
        feats["readme_richness"] = (
            _col(X, "readme_num_headings").fillna(0.0)
            + 2.0 * _col(X, "readme_num_images").fillna(0.0)
            + _col(X, "readme_num_code_blocks").fillna(0.0)
        )
        feats["grind_share"] = _col(X, "pct_commits_weekend").fillna(0.0) + _col(
            X, "pct_commits_late_night"
        ).fillna(0.0)

        feats["del_add_ratio"] = lines_del / (lines_add + 1.0)
        feats["loc_per_source_file"] = loc / (src_files + 1.0)
        feats["commits_per_source_file"] = num_commits / (src_files + 1.0)
        feats["branches_per_commit"] = _col(X, "num_branches") / (num_commits + 1.0)
        feats["issues_per_commit"] = _col(X, "num_issues") / (num_commits + 1.0)
        feats["prs_per_commit"] = _col(X, "num_pull_requests") / (num_commits + 1.0)
        feats["stars_per_commit"] = _col(X, "stars") / (num_commits + 1.0)
        feats["forks_per_commit"] = _col(X, "forks") / (num_commits + 1.0)
        authors = _col(X, "num_commit_authors")
        feats["commit_authors_per_commit"] = authors / (num_commits + 1.0)
        feats["commits_per_author"] = num_commits / authors.fillna(1.0).clip(lower=1.0)

        log_asset = np.log1p(asset_mb.clip(lower=0.0))
        feats["game_asset_effort"] = _col(X, "uses_game_engine").fillna(0.0) * log_asset
        feats["art_asset_effort"] = _col(X, "has_custom_art").fillna(0.0) * log_asset
        feats["img_asset_effort"] = _col(X, "num_image_files") * log_asset
        feats["audio_asset_effort"] = _col(X, "num_audio_files") * log_asset
        feats["model_asset_effort"] = _col(X, "num_3d_model_files") * log_asset
        feats["font_asset_effort"] = _col(X, "num_font_files") * log_asset
        feats["total_media_files"] = (
            _col(X, "num_image_files").fillna(0.0).clip(lower=0.0)
            + _col(X, "num_audio_files").fillna(0.0).clip(lower=0.0)
            + _col(X, "num_3d_model_files").fillna(0.0).clip(lower=0.0)
            + _col(X, "num_font_files").fillna(0.0).clip(lower=0.0)
        )
        feats["non_code_effort"] = log_asset * (
            1.0
            + _col(X, "has_custom_art").fillna(0.0)
            + _col(X, "uses_game_engine").fillna(0.0)
        ) + 0.4 * np.log1p(total_doc_words.clip(lower=0.0))

        feats["log_deps"] = np.log1p(_col(X, "num_dependencies").clip(lower=0.0))
        feats["log_pages"] = np.log1p(_col(X, "page_weight_kb").clip(lower=0.0))
        feats["log_desc_words"] = np.log1p(
            _col(X, "description_word_count").clip(lower=0.0)
        )
        feats["pct_primary_lang"] = _col(X, "pct_primary_language").fillna(0.0)
        feats["log_test_files"] = np.log1p(_col(X, "num_test_files").clip(lower=0.0))
        feats["log_commit_authors"] = np.log1p(authors.clip(lower=0.0))

        feats["has_git_history"] = (num_commits.fillna(0.0) > 0).astype(float)
        feats["has_readme"] = (
            _col(X, "readme_word_count").fillna(0.0) > 0
        ).astype(float)
        feats["has_live_site"] = _col(X, "url_is_live")

    X = pd.concat((X, pd.DataFrame(feats, index=X.index)), axis=1)

    log_feats = {
        f"log_{col}": np.log1p(pd.to_numeric(X[col], errors="coerce").clip(lower=0.0))
        for col in LOG1P_COLS
        if col in X.columns
    }
    if log_feats:
        X = pd.concat((X, pd.DataFrame(log_feats, index=X.index)), axis=1)

    return X.replace((np.inf, -np.inf), np.nan).copy()


def _empirical_pct_rank(sorted_ref, values):
    """Maps values strictly into [0.0, 1.0] using training group ECDF (100% OOD-safe)."""
    if len(sorted_ref) == 0:
        return np.full(len(values), 0.5, dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    mask = ~np.isnan(values)
    if np.any(mask):
        v = values[mask]
        left = np.searchsorted(sorted_ref, v, side="left")
        right = np.searchsorted(sorted_ref, v, side="right")
        out[mask] = 0.5 * (left + right) / len(sorted_ref)
    return out


class DualViewPipeline:
    """Bounded, OOD-safe 3-view pipeline with 3-repeat Stratified OOF Target Encoding,
    within-category ECDF percentile ranks, and category-aware SVR_QT view."""

    def __init__(self, imp_threshold=0.0008):
        self.imp_threshold = imp_threshold
        self.active_cat_cols_ = []
        self.cat_medians_ = {}
        self.global_medians_ = {}
        self.cat_ecdf_ = {}
        self.global_ecdf_ = {}
        self.te_ = None
        self.te2_ = None
        self.te_cols_ = []
        self.inter_pairs_ = []
        self.te_inter_cols_ = []
        self.cat_dtypes_ = {}
        self.dummy_cols_ = []
        self.qt_dummy_cols_ = []
        self.num_cols_ = []
        self.tree_cols_ = []

    def _raw_cols(self, df):
        return [c for c in df.columns if c not in EXCLUDED_COLS]

    def _build_inter_df(self, cats_raw):
        data = {}
        for c1, c2 in self.inter_pairs_:
            data[f"{c1}__{c2}"] = cats_raw[c1] + "__" + cats_raw[c2]
        return pd.DataFrame(data, index=cats_raw.index)

    def fit_transform(self, df, y, seed=1):
        X = add_domain_features(df[self._raw_cols(df)])
        y = np.asarray(y, dtype=float)
        extra = {}

        self.active_cat_cols_ = [
            c
            for c in X.columns
            if c in CAT_COLS
            or (
                (
                    isinstance(X[c].dtype, pd.CategoricalDtype)
                    or pd.api.types.is_object_dtype(X[c])
                    or pd.api.types.is_string_dtype(X[c])
                )
                and X[c].nunique(dropna=True) <= 120
            )
        ]

        if "project_category" in X.columns:
            cat_key = X["project_category"].fillna("missing").astype(str)
            for col in GROUP_MEDIAN_COLS:
                if col not in X.columns:
                    continue
                med = X.groupby("project_category")[col].median()
                glob = float(X[col].median())
                self.cat_medians_[col] = med
                self.global_medians_[col] = glob
                mapped = X["project_category"].map(med).fillna(glob)
                extra[f"{col}_vs_cat_median"] = np.clip(X[col] / (mapped + 1.0), 0.0, 200.0)
                extra[f"log_{col}_vs_cat_med"] = np.clip(
                    np.log1p(X[col].clip(lower=0.0)) - np.log1p(mapped.clip(lower=0.0)),
                    -10.0,
                    10.0,
                )

                # Scale-invariant percentile rank within project_category
                col_num = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
                self.global_ecdf_[col] = np.sort(col_num[~np.isnan(col_num)])
                pct_arr = np.full(len(X), np.nan, dtype=float)
                for g_val, idx_pos in cat_key.groupby(cat_key).groups.items():
                    pos = X.index.get_indexer(idx_pos)
                    sub_v = col_num[pos]
                    ref = np.sort(sub_v[~np.isnan(sub_v)])
                    if len(ref) < 5:
                        ref = self.global_ecdf_[col]
                    self.cat_ecdf_[(col, g_val)] = ref
                    pct_arr[pos] = _empirical_pct_rank(ref, sub_v)
                extra[f"pct_rank_{col}_in_cat"] = pct_arr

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
                extra[f"{col}_vs_{grp}_median"] = np.clip(
                    X[col] / (mapped + 1.0), 0.0, 200.0
                )

        if self.active_cat_cols_:
            cats_raw = X[self.active_cat_cols_].fillna("missing").astype(str)
            self.te_cols_ = [f"te_{c}" for c in self.active_cat_cols_]

            candidate_pairs = (
                ("project_category", "primary_language"),
                ("project_category", "framework"),
                ("primary_language", "framework"),
            )
            self.inter_pairs_ = [
                (a, b)
                for a, b in candidate_pairs
                if a in cats_raw.columns and b in cats_raw.columns
            ]
            self.te_inter_cols_ = [f"te_{a}__{b}" for a, b in self.inter_pairs_]

            # 3-Repeat Stratified 10-Fold OOF Target Encoding
            te_accum = np.zeros((len(X), len(self.active_cat_cols_)), dtype=float)
            te_seeds = (seed, seed + 17, seed + 31)
            inter_df = self._build_inter_df(cats_raw) if self.inter_pairs_ else None
            te2_accum = (
                np.zeros((len(X), len(self.inter_pairs_)), dtype=float)
                if self.inter_pairs_
                else None
            )

            te_final = None
            te2_final = None
            for s_te in te_seeds:
                try:
                    y_bins = make_y_bins(y, n_bins=15)
                    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=s_te)
                    splits = list(skf.split(cats_raw, y_bins))
                    te = TargetEncoder(target_type="continuous", smooth="auto", cv=splits)
                    te2 = (
                        TargetEncoder(target_type="continuous", smooth="auto", cv=splits)
                        if self.inter_pairs_
                        else None
                    )
                except Exception:
                    te_cv = KFold(n_splits=10, shuffle=True, random_state=s_te)
                    te = TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
                    te2 = (
                        TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv)
                        if self.inter_pairs_
                        else None
                    )

                te_accum += te.fit_transform(cats_raw, y) / len(te_seeds)
                te_final = te
                if self.inter_pairs_:
                    te2_accum += te2.fit_transform(inter_df, y) / len(te_seeds)
                    te2_final = te2

            self.te_ = te_final
            self.te2_ = te2_final

            for idx, col_name in enumerate(self.te_cols_):
                extra[col_name] = te_accum[:, idx]
            if self.inter_pairs_:
                for idx, col_name in enumerate(self.te_inter_cols_):
                    extra[col_name] = te2_accum[:, idx]

            for c in self.active_cat_cols_:
                all_cats = sorted(set(cats_raw[c].unique()) | {"missing"})
                self.cat_dtypes_[c] = pd.CategoricalDtype(categories=all_cats)
        else:
            cats_raw = pd.DataFrame(index=X.index)

        if extra:
            X = pd.concat((X, pd.DataFrame(extra, index=X.index)), axis=1)

        drop_non_num = [
            c
            for c in X.columns
            if c in self.active_cat_cols_
            or pd.api.types.is_object_dtype(X[c])
            or pd.api.types.is_string_dtype(X[c])
        ]
        num_base = (
            X.drop(columns=drop_non_num, errors="ignore")
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .replace((np.inf, -np.inf), np.nan)
        )
        self.num_cols_ = [
            c for c in num_base.columns if num_base[c].nunique(dropna=True) > 1
        ]
        num_clean = num_base[self.num_cols_].copy()

        if self.active_cat_cols_:
            cat_df = pd.DataFrame(
                {c: cats_raw[c].astype(self.cat_dtypes_[c]) for c in self.active_cat_cols_},
                index=X.index,
            )
            X_hgb = pd.concat((num_clean, cat_df), axis=1)
            dummies = pd.get_dummies(cats_raw, prefix=self.active_cat_cols_).astype(float)
            self.dummy_cols_ = dummies.columns.tolist()
            min_doc = max(25, int(0.008 * len(X)))
            self.qt_dummy_cols_ = [
                c for c in self.dummy_cols_ if dummies[c].sum() >= min_doc
            ]
            X_qt = pd.concat((num_clean, dummies[self.qt_dummy_cols_]), axis=1)
            X_all = pd.concat((num_clean, dummies), axis=1)
        else:
            X_hgb = num_clean.copy()
            X_qt = num_clean.copy()
            self.dummy_cols_ = []
            self.qt_dummy_cols_ = []
            X_all = num_clean.copy()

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
        if not self.tree_cols_:
            self.tree_cols_ = X_all.columns.tolist()
        X_tree = X_all[self.tree_cols_].fillna(-1.0).copy()

        return X_tree, X_hgb, X_qt

    def transform(self, df):
        raw_df = pd.DataFrame(index=df.index)
        for c in self._raw_cols(df):
            raw_df[c] = df[c]
        X = add_domain_features(raw_df)
        extra = {}

        if "project_category" in X.columns:
            cat_key = X["project_category"].fillna("missing").astype(str)
            for col in GROUP_MEDIAN_COLS:
                if col not in X.columns or col not in self.cat_medians_:
                    continue
                med = self.cat_medians_[col]
                glob = self.global_medians_[col]
                mapped = X["project_category"].map(med).fillna(glob)
                extra[f"{col}_vs_cat_median"] = np.clip(X[col] / (mapped + 1.0), 0.0, 200.0)
                extra[f"log_{col}_vs_cat_med"] = np.clip(
                    np.log1p(X[col].clip(lower=0.0)) - np.log1p(mapped.clip(lower=0.0)),
                    -10.0,
                    10.0,
                )

                if col in self.global_ecdf_:
                    col_num = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
                    pct_arr = np.full(len(X), np.nan, dtype=float)
                    glob_ref = self.global_ecdf_[col]
                    for g_val, idx_pos in cat_key.groupby(cat_key).groups.items():
                        pos = X.index.get_indexer(idx_pos)
                        ref = self.cat_ecdf_.get((col, g_val), glob_ref)
                        pct_arr[pos] = _empirical_pct_rank(ref, col_num[pos])
                    extra[f"pct_rank_{col}_in_cat"] = pct_arr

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
                extra[f"{col}_vs_{grp}_median"] = np.clip(
                    X[col] / (mapped + 1.0), 0.0, 200.0
                )

        if self.active_cat_cols_:
            cats_raw = pd.DataFrame(
                {
                    c: X[c].fillna("missing").astype(str)
                    if c in X.columns
                    else pd.Series("missing", index=X.index)
                    for c in self.active_cat_cols_
                },
                index=X.index,
            )
            te_vals = self.te_.transform(cats_raw)
            for idx, col_name in enumerate(self.te_cols_):
                extra[col_name] = te_vals[:, idx]

            if self.inter_pairs_:
                inter_df = self._build_inter_df(cats_raw)
                te2_vals = self.te2_.transform(inter_df)
                for idx, col_name in enumerate(self.te_inter_cols_):
                    extra[col_name] = te2_vals[:, idx]

            cats_safe = cats_raw.copy()
            for c in self.active_cat_cols_:
                valid = set(self.cat_dtypes_[c].categories)
                cats_safe[c] = np.where(cats_safe[c].isin(valid), cats_safe[c], "missing")
        else:
            cats_safe = pd.DataFrame(index=X.index)

        if extra:
            X = pd.concat((X, pd.DataFrame(extra, index=X.index)), axis=1)

        drop_non_num = [
            c
            for c in X.columns
            if c in self.active_cat_cols_
            or pd.api.types.is_object_dtype(X[c])
            or pd.api.types.is_string_dtype(X[c])
        ]
        num_base = (
            X.drop(columns=drop_non_num, errors="ignore")
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .replace((np.inf, -np.inf), np.nan)
        )
        num_clean = num_base.reindex(columns=self.num_cols_, fill_value=np.nan).copy()

        if self.active_cat_cols_:
            cat_df = pd.DataFrame(
                {c: cats_safe[c].astype(self.cat_dtypes_[c]) for c in self.active_cat_cols_},
                index=X.index,
            )
            X_hgb = pd.concat((num_clean, cat_df), axis=1)
            dummies = pd.get_dummies(cats_safe, prefix=self.active_cat_cols_).astype(float)
            dummies = dummies.reindex(columns=self.dummy_cols_, fill_value=0.0)
            qt_dum = dummies.reindex(columns=self.qt_dummy_cols_, fill_value=0.0)
            X_qt = pd.concat((num_clean, qt_dum), axis=1)
            X_all = pd.concat((num_clean, dummies), axis=1)
        else:
            X_hgb = num_clean.copy()
            X_qt = num_clean.copy()
            X_all = num_clean.copy()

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
            "HistGB_ColSub",
            "hgb",
            HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.022,
                max_iter=550,
                max_leaf_nodes=25,
                min_samples_leaf=22,
                max_features=0.45,
                l2_regularization=3.5,
                categorical_features="from_dtype",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=28,
                random_state=seed + 177,
            ),
        ),
        (
            "SVR_QT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median"),
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=200,
                    random_state=seed,
                ),
                StandardScaler(),
                FunctionTransformer(clip_std, validate=False),
                SVR(kernel="rbf", C=2.2, epsilon=0.05),
            ),
        ),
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
    ]

    if HAS_CATBOOST:
        models.extend(
            (
                (
                    "CatBoost_D6",
                    "cboost",
                    CatBoostRegressor(
                        iterations=1050,
                        learning_rate=0.03,
                        depth=6,
                        l2_leaf_reg=4.8,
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
                    "CatBoost_Huber",
                    "cboost",
                    CatBoostRegressor(
                        loss_function="Huber:delta=1.0",
                        iterations=1050,
                        learning_rate=0.03,
                        depth=6,
                        l2_leaf_reg=5.0,
                        bootstrap_type="Bernoulli",
                        subsample=0.82,
                        rsm=0.78,
                        random_seed=seed + 66,
                        thread_count=2,
                        verbose=0,
                        allow_writing_files=False,
                    ),
                ),
            )
        )

    if HAS_XGB:
        models.extend(
            (
                (
                    "XGB_Depth6",
                    "hgb",
                    XGBRegressor(
                        n_estimators=580,
                        learning_rate=0.02,
                        max_depth=6,
                        min_child_weight=12,
                        subsample=0.80,
                        colsample_bytree=0.55,
                        colsample_bylevel=0.75,
                        reg_alpha=0.5,
                        reg_lambda=4.0,
                        max_cat_to_onehot=4,
                        tree_method="hist",
                        enable_categorical=True,
                        n_jobs=2,
                        random_state=seed + 99,
                        verbosity=0,
                    ),
                ),
                (
                    "XGB_Lossguide",
                    "hgb",
                    XGBRegressor(
                        n_estimators=600,
                        learning_rate=0.02,
                        grow_policy="lossguide",
                        max_leaves=31,
                        max_depth=0,
                        min_child_weight=16,
                        subsample=0.80,
                        colsample_bytree=0.48,
                        reg_alpha=0.8,
                        reg_lambda=4.5,
                        max_cat_to_onehot=4,
                        tree_method="hist",
                        enable_categorical=True,
                        n_jobs=2,
                        random_state=seed + 199,
                        verbosity=0,
                    ),
                ),
                (
                    "XGB_Depth7_Sub",
                    "hgb",
                    XGBRegressor(
                        n_estimators=520,
                        learning_rate=0.02,
                        max_depth=7,
                        min_child_weight=18,
                        subsample=0.78,
                        colsample_bytree=0.42,
                        colsample_bylevel=0.70,
                        reg_alpha=1.0,
                        reg_lambda=5.5,
                        max_cat_to_onehot=4,
                        tree_method="hist",
                        enable_categorical=True,
                        n_jobs=2,
                        random_state=seed + 299,
                        verbosity=0,
                    ),
                ),
                (
                    "XGB_ColSub",
                    "hgb",
                    XGBRegressor(
                        n_estimators=650,
                        learning_rate=0.02,
                        max_depth=5,
                        min_child_weight=14,
                        subsample=0.82,
                        colsample_bytree=0.35,
                        colsample_bylevel=0.70,
                        reg_alpha=0.6,
                        reg_lambda=4.0,
                        max_cat_to_onehot=4,
                        tree_method="hist",
                        enable_categorical=True,
                        n_jobs=2,
                        random_state=seed + 349,
                        verbosity=0,
                    ),
                ),
                (
                    "XGB_Huber",
                    "hgb",
                    XGBRegressor(
                        objective="reg:pseudohubererror",
                        huber_slope=1.0,
                        n_estimators=600,
                        learning_rate=0.024,
                        max_depth=5,
                        min_child_weight=14,
                        subsample=0.80,
                        colsample_bytree=0.55,
                        reg_alpha=0.6,
                        reg_lambda=4.0,
                        max_cat_to_onehot=4,
                        tree_method="hist",
                        enable_categorical=True,
                        n_jobs=2,
                        random_state=seed + 399,
                        verbosity=0,
                    ),
                ),
            )
        )

    if HAS_LGBM:
        models.append(
            (
                "LGBM_LeafWise",
                "hgb",
                LGBMRegressor(
                    n_estimators=580,
                    learning_rate=0.02,
                    num_leaves=31,
                    min_child_samples=20,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=0.5,
                    reg_lambda=3.5,
                    n_jobs=2,
                    random_state=seed + 55,
                    verbose=-1,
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
    """Nested-CV blend starting at shrink=0.0 so weak models aren't forced in."""
    n_samples, n_models = oof_log.shape
    low_clip = float(y_log.min())
    high_clip = float(y_log.max())

    indiv_scores = np.array(
        [rmsle_log(np.clip(oof_log[:, i], low_clip, high_clip), y_log) for i in range(n_models)]
    )
    top_k = min(6, n_models)
    top_idx = np.argsort(indiv_scores)[:top_k]
    w_topk_avg = np.zeros(n_models)
    w_topk_avg[top_idx] = 1.0 / top_k

    kf_meta = KFold(n_splits=10, shuffle=True, random_state=42)
    shrink_grid = (0.0, 0.04, 0.08, 0.14, 0.22, 0.32)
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
    best_w = np.where(best_w >= 0.01, best_w, 0.0)
    best_w = best_w / best_w.sum() if best_w.sum() > 0 else w_topk_avg

    final_obj = rmsle_log(np.clip(oof_log @ best_w, low_clip, high_clip), y_log)
    return best_w, final_obj


def _de_shrink_loss(params, pred_vec, target_vec, low_clip, high_clip):
    scale_a, shift_b = params
    clipped = np.clip(scale_a * pred_vec + shift_b, low_clip, high_clip)
    return rmsle_log(clipped, target_vec)


def fit_bounded_de_shrinkage(base_oof, y_log):
    """Strictly bounded 2-param OOF de-shrinkage: a in (0.95, 1.08), b in (-0.15, 0.15).
    Undoes regularized tree compression toward the mean with zero OOD extrapolation risk."""
    low_clip = float(y_log.min())
    high_clip = float(y_log.max())
    raw_score = rmsle_log(np.clip(base_oof, low_clip, high_clip), y_log)

    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=11)
    y_bins = make_y_bins(y_log, n_bins=15)
    oof_cal = np.zeros_like(y_log)
    bounds = ((0.95, 1.08), (-0.15, 0.15))
    init_guess = np.array((1.0, 0.0), dtype=float)

    for tr_i, va_i in kf.split(base_oof.reshape(-1, 1), y_bins):
        b_tr, y_tr = base_oof[tr_i], y_log[tr_i]
        res = minimize(
            _de_shrink_loss,
            init_guess,
            args=(b_tr, y_tr, low_clip, high_clip),
            method="L-BFGS-B",
            bounds=bounds,
        )
        if res.success:
            a_f, b_f = res.x
        else:
            a_f, b_f = 1.0, 0.0
        oof_cal[va_i] = np.clip(a_f * base_oof[va_i] + b_f, low_clip, high_clip)

    cal_score = rmsle_log(oof_cal, y_log)
    if cal_score < raw_score - 2e-5:
        res_full = minimize(
            _de_shrink_loss,
            init_guess,
            args=(base_oof, y_log, low_clip, high_clip),
            method="L-BFGS-B",
            bounds=bounds,
        )
        if res_full.success:
            a_raw, b_raw = res_full.x
            a_opt, b_opt = float(a_raw), float(b_raw)
        else:
            a_opt, b_opt = 1.0, 0.0
        print(
            f"  De-Shrinkage Calibration      : a={a_opt:.4f}, b={b_opt:+.4f} "
            f"(OOF {raw_score:.5f} -> {cal_score:.5f})"
        )
        return a_opt, b_opt, oof_cal

    return 1.0, 0.0, np.clip(base_oof, low_clip, high_clip)
