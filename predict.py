import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, TargetEncoder
from sklearn.svm import LinearSVR

HOURS_CAP = 140.7
EXCLUDED_COLS = ("project_id", "load_time_ms")

# Nominal string columns -> target encoded (unseen categories map to global mean)
CAT_COLS = ["primary_language", "framework", "hosting_type", "project_category"]

# Boolean columns: explicit normalization so bool/object/str/int all behave
# identically on 20-row and 500-row test files regardless of NaN presence.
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

# Ordinal string columns -> explicit integer mapping
ORDINAL_MAPS = {
    "commit_cadence": {"sporadic": 0, "daily": 1, "frequent": 2},
    "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}

# Continuous inputs fed to linear/neural models are quantile-transformed;
# log1p transforms of skewed counts keep tree models stable.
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

# Group-median features are computed per project_category inside each fold.
GROUP_MEDIAN_COLS = ["lines_of_code", "asset_size_mb"]

# Missingness flags that are informative on their own.
FLAG_COLS = ["has_git_history", "has_readme", "has_live_site"]


def rmsle_log(pred_log, y_log):
    """Exact RMSLE computed in log1p space (lower wins)."""
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


def normalize_booleans(X):
    for c in BOOL_COLS:
        if c in X.columns:
            X[c] = X[c].map(BOOL_MAP)
    return X


def map_ordinals(X):
    for c, m in ORDINAL_MAPS.items():
        if c in X.columns:
            X[c] = X[c].map(m)
    return X


def add_domain_features(X):
    X = X.copy()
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
    X["real_loc"] = X["lines_of_code"] * (1 - X["pct_code_in_first_commit"])
    X["exec_loc"] = X["lines_of_code"] * (
        1 - X["comment_line_ratio"].fillna(0).clip(0, 1)
    )
    X["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1)
    X["net_code_ratio"] = X["lines_of_code"] / (X["lines_added_total"] + 1)
    X["sustained_effort"] = np.log1p(
        X["active_commit_days"].clip(lower=0)
    ) * np.log1p(X["real_lines_added"].clip(lower=0))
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

    # Domain missingness flags (computed before any imputation).
    X["has_git_history"] = (X["num_commits"].fillna(0) > 0).astype(float)
    X["has_readme"] = (X["readme_word_count"].fillna(0) > 0).astype(float)
    X["has_live_site"] = X["url_is_live"]

    for col in LOG1P_COLS:
        if col in X.columns:
            X[f"log_{col}"] = np.log1p(X[col].clip(lower=0))

    return X


class FeaturePipeline:
    """Leak-free feature pipeline. All stateful fitting happens inside
    FeaturePipeline.fit_transform / fit, never on the full data prior to a
    CV split. Unseen categorical values at transform time map to the global
    target mean (TargetEncoder) or global median (group medians)."""

    def __init__(self):
        self.cat_medians_ = {}
        self.global_medians_ = {}
        self.te_ = None
        self.num_cols_ = []
        self.tree_num_cols_ = []
        self.te_cols_ = []

    def _raw_cols(self, df):
        return [c for c in df.columns if c not in EXCLUDED_COLS]

    def _base_frame(self, df):
        cols = self._raw_cols(df)
        X = df[cols].copy()
        X = normalize_booleans(X)
        X = map_ordinals(X)
        X = add_domain_features(X)
        return X.replace([np.inf, -np.inf], np.nan)

    def fit_transform(self, df, y):
        X = self._base_frame(df)
        y = np.asarray(y, dtype=float)

        # Group medians fit strictly on this fold's training data.
        cat_col = X["project_category"] if "project_category" in X.columns else None
        for col in GROUP_MEDIAN_COLS:
            if col not in X.columns:
                continue
            med = X.groupby(cat_col)[col].median() if cat_col is not None else pd.Series(dtype=float)
            self.cat_medians_[col] = med
            self.global_medians_[col] = float(X[col].median())
            X[f"{col}_vs_cat_median"] = X[col] / X["project_category"].map(med)
            X[f"{col}_resid_cat_median"] = X[col] - X["project_category"].map(med)

        # Target encoding with internal cross-fitting (leak-free OOF encoding).
        te_names = [f"te_{c}" for c in CAT_COLS]
        self.te_cols_ = te_names
        cats = X[CAT_COLS].fillna("missing").astype(str)
        try:
            te_cv = KFold(n_splits=5, shuffle=True, random_state=1)
            te = TargetEncoder(
                target_type="continuous", smooth="auto", cv=te_cv
            )
            X[te_names] = te.fit_transform(cats, y)
        except Exception:
            te_cv = KFold(n_splits=5, shuffle=True, random_state=1)
            te = TargetEncoder(
                target_type="continuous", smooth="auto", cv=5
            )
            X[te_names] = te.fit_transform(cats, y)
        self.te_ = te

        # Numeric view used by tree models (TE included) and native-cat HGB.
        num_cols = [c for c in X.columns if c not in CAT_COLS]
        self.num_cols_ = num_cols
        tree_num_cols = [c for c in num_cols if c not in te_names]
        self.tree_num_cols_ = tree_num_cols
        X_num = X[self.num_cols_].apply(pd.to_numeric, errors="coerce").astype(float)
        X_num = X_num.replace([np.inf, -np.inf], np.nan)
        X_cat = X[CAT_COLS].copy()
        return X_num, X_cat

    def transform(self, df):
        X = self._base_frame(df)
        for col in GROUP_MEDIAN_COLS:
            if col not in X.columns or col not in self.cat_medians_:
                continue
            med = self.cat_medians_[col]
            glob = self.global_medians_[col]
            mapped = X["project_category"].map(med).fillna(glob)
            X[f"{col}_vs_cat_median"] = X[col] / mapped
            X[f"{col}_resid_cat_median"] = X[col] - mapped

        te_names = self.te_cols_
        cats = X[CAT_COLS].fillna("missing").astype(str)
        X[te_names] = self.te_.transform(cats)

        X_num = X[self.num_cols_].apply(pd.to_numeric, errors="coerce").astype(float)
        X_num = X_num.replace([np.inf, -np.inf], np.nan)
        X_cat = X[CAT_COLS].copy()
        return X_num, X_cat


def get_fold_models(seed):
    """Diverse regularized model zoo. mode:
    - 'filled': tree models on median-imputed numeric view
    - 'nan_ok': HistGradientBoosting on numeric + native categorical view
    - 'qt': QuantileTransformer + linear/neural model on numeric view"""
    return [
        (
            "ExtraTrees",
            "filled",
            ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=25,
                max_features=0.7,
                n_jobs=-1,
                random_state=seed,
            ),
        ),
        (
            "RandomForest",
            "filled",
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=20,
                max_features=0.6,
                n_jobs=-1,
                random_state=seed,
            ),
        ),
        (
            "GradientBoosting",
            "filled",
            GradientBoostingRegressor(
                n_estimators=300,
                min_samples_leaf=20,
                max_features=0.6,
                subsample=0.75,
                learning_rate=0.03,
                random_state=seed,
            ),
        ),
        (
            "HistGB_Native",
            "nan_ok",
            HistGradientBoostingRegressor(
                learning_rate=0.03,
                max_iter=600,
                max_leaf_nodes=31,
                min_samples_leaf=24,
                max_features=0.75,
                l2_regularization=2.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=seed,
            ),
        ),
        (
            "HistGB_Deep",
            "nan_ok",
            HistGradientBoostingRegressor(
                learning_rate=0.02,
                max_iter=800,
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
            "RidgeQT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal", n_quantiles=200, random_state=seed
                ),
                RidgeCV(alphas=np.logspace(-1, 4, 30)),
            ),
        ),
        (
            "LinearSVRQT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal", n_quantiles=200, random_state=seed
                ),
                LinearSVR(C=5.0, random_state=seed, max_iter=2000, tol=1e-3),
            ),
        ),
        (
            "MLPQT",
            "qt",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(
                    output_distribution="normal", n_quantiles=200, random_state=seed
                ),
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    alpha=3.0,
                    learning_rate_init=0.003,
                    max_iter=300,
                    early_stopping=True,
                    n_iter_no_change=20,
                    random_state=seed,
                ),
            ),
        ),
    ]


def fit_model_on_view(mode, model, X_num, X_cat, y, cat_indices):
    if mode == "filled":
        imp = SimpleImputer(strategy="median")
        X_fit = imp.fit_transform(X_num)
        model.fit(X_fit, y)
        return ("filled", imp, model, None, None, None)
    if mode == "nan_ok":
        model.fit(X_num, X_cat, y)
        return ("nan_ok", model, None, X_num.columns.tolist(), cat_indices, None)
    # qt: model is a pipeline; clone-free fit directly
    model.fit(X_num, y)
    return ("qt", model, None, None, None, None)


def predict_model(view, X_num, X_cat):
    mode, obj, *_ = view
    if mode == "filled":
        _, imp, model, _, _, _ = view
        return model.predict(imp.transform(X_num))
    if mode == "nan_ok":
        _, model, _, _, _, _ = view
        return model.predict(X_num, X_cat)
    return obj.predict(X_num)


# sklearn 1.9 HistGradientBoostingRegressor accepts (X, y) with categorical
# columns detected by object dtype; we pass cat columns as a separate frame
# via a thin wrapper that merges them in at fit/predict time.
class CatHGBWrapper:
    def __init__(self, model, cat_indices, cat_names):
        self.model = model
        self.cat_indices = cat_indices
        self.cat_names = cat_names
        self.num_cols_ = None

    def fit(self, X_num, X_cat, y):
        self.num_cols_ = list(X_num.columns)
        X = X_num.copy()
        for c in self.cat_names:
            X[c] = X_cat[c].astype("category")
        self.model.fit(X, y)
        return self

    def predict(self, X_num, X_cat):
        X = X_num.copy()
        for c in self.cat_names:
            X[c] = X_cat[c].astype("category")
        return self.model.predict(X)


def cv_oof(train_df, y_log, n_splits=10, random_state=1, verbose=False):
    """Repeated/stratified-free KFold OOF on train_df. Returns per-model OOF
    log-predictions and per-fold RMSLEs."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_models = len(get_fold_models(1))
    oof_log = np.zeros((len(train_df), n_models))
    fold_rmsle = np.zeros((n_splits, n_models))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_df)):
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        y_tr = y_log[tr_idx]
        y_va = y_log[va_idx]

        pipe = FeaturePipeline()
        Xtr_num, Xtr_cat = pipe.fit_transform(tr_df, y_tr)
        Xva_num, Xva_cat = pipe.transform(va_df)

        cat_names = CAT_COLS
        cat_indices = [list(Xtr_num.columns).index(c) for c in []]  # unused

        views = []
        for name, mode, model in get_fold_models(42 + fold):
            if mode == "nan_ok":
                wrapped = CatHGBWrapper(
                    __import__("copy").copy(model) if False else model,
                    None,
                    cat_names,
                )
                wrapped.fit(Xtr_num, Xtr_cat, y_tr)
                views.append((name, mode, wrapped))
            else:
                views.append((name, mode, model))

        for m_idx, (name, mode, model) in enumerate(views):
            if mode == "filled":
                imp = SimpleImputer(strategy="median")
                model.fit(imp.fit_transform(Xtr_num), y_tr)
                pred = model.predict(imp.transform(Xva_num))
            elif mode == "nan_ok":
                pred = model.predict(Xva_num, Xva_cat)
            else:
                model.fit(Xtr_num, y_tr)
                pred = model.predict(Xva_num)
            pred = np.clip(pred, np.min(y_log), np.max(y_log))
            oof_log[va_idx, m_idx] = pred
            fold_rmsle[fold, m_idx] = rmsle_log(pred, y_va)
            if verbose:
                print(f"  fold {fold} {name:<14} RMSLE: {fold_rmsle[fold, m_idx]:.4f}")

    return oof_log, fold_rmsle


def learn_blend_weights(oof_log, y_log):
    """Non-negative convex ensemble weights (w >= 0, sum(w) == 1) in log1p
    space. Convex combinations never overshoot base models on unseen data."""
    n_models = oof_log.shape[1]
    best_w = np.full(n_models, 1.0 / n_models)
    best_obj = rmsle_log(oof_log @ best_w, y_log)

    starts = [np.full(n_models, 1.0 / n_models)]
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
    best_w = np.clip(best_w, 0, 1)
    if best_w.sum() > 0:
        best_w = best_w / best_w.sum()
    return best_w, best_obj


def blend_predict(test_log, weights):
    return test_log @ weights


def train_and_predict(train_df, test_df, n_splits=10, random_state=1):
    """Train on 100% of train_df via n_splits-fold CV, blending base models
    with convex weights learned on OOF log1p predictions. Average the per-fold
    ensembles on test.csv for variance reduction."""
    y_train = train_df["hours_spent"].values
    log_y = np.log1p(y_train)
    min_h = float(np.min(y_train))

    # Raw input features selected dynamically from test_df.columns
    # (project_id excluded). train-only label columns never appear here.
    raw_cols = [c for c in test_df.columns if c not in EXCLUDED_COLS]
    train_df = train_df[raw_cols].copy()
    test_df = test_df[raw_cols].copy()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_models = len(get_fold_models(1))
    oof_log = np.zeros((len(train_df), n_models))
    test_log = np.zeros((len(test_df), n_models, n_splits))

    model_names = [n for n, _, _ in get_fold_models(1)]

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_df)):
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        y_tr = log_y[tr_idx]
        y_va = log_y[va_idx]

        pipe = FeaturePipeline()
        Xtr_num, Xtr_cat = pipe.fit_transform(tr_df, y_tr)
        Xva_num, Xva_cat = pipe.transform(va_df)
        Xte_num, Xte_cat = pipe.transform(test_df)

        views = []
        for name, mode, model in get_fold_models(42 + fold):
            if mode == "nan_ok":
                wrapped = CatHGBWrapper(model, None, CAT_COLS)
                wrapped.fit(Xtr_num, Xtr_cat, y_tr)
                views.append((name, mode, wrapped))
            else:
                views.append((name, mode, model))

        fold_test_preds = np.zeros((len(test_df), n_models))
        for m_idx, (name, mode, model) in enumerate(views):
            if mode == "filled":
                imp = SimpleImputer(strategy="median")
                model.fit(imp.fit_transform(Xtr_num), y_tr)
                oof_log[va_idx, m_idx] = model.predict(imp.transform(Xva_num))
                fold_test_preds[:, m_idx] = model.predict(imp.transform(Xte_num))
            elif mode == "nan_ok":
                oof_log[va_idx, m_idx] = model.predict(Xva_num, Xva_cat)
                fold_test_preds[:, m_idx] = model.predict(Xte_num, Xte_cat)
            else:
                model.fit(Xtr_num, y_tr)
                oof_log[va_idx, m_idx] = model.predict(Xva_num)
                fold_test_preds[:, m_idx] = model.predict(Xte_num)
        test_log[:, :, fold] = fold_test_preds

    weights, oof_rmsle = learn_blend_weights(oof_log, log_y)
    print(f"Blend weights: {np.round(weights, 4)}")
    print(f"Train OOF RMSLE (log space): {oof_rmsle:.5f}")

    # Average per-fold ensembles on test, then apply convex weights.
    test_mean = test_log.mean(axis=2)
    pred_log = blend_predict(test_mean, weights)
    pred_log = np.clip(pred_log, np.min(log_y), np.max(log_y))
    preds = np.expm1(pred_log).clip(min_h, HOURS_CAP)
    preds = np.nan_to_num(preds, nan=min_h, posinf=HOURS_CAP, neginf=min_h)

    out = pd.DataFrame({"project_id": test_df["project_id"], "hours_spent": preds})
    return out, oof_rmsle


def main():
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")

    # Raw input features selected dynamically from test_df.columns
    # (project_id excluded). train-only label columns never appear here.
    out, _ = train_and_predict(train_df, test_df)
    out["hours_spent"] = np.round(out["hours_spent"], 4)
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(out)} predictions to predictions.csv")


if __name__ == "__main__":
    main()
