import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

t0 = time.time()
projects_data = pd.read_csv("./train.csv")
y = projects_data["hours_spent"].values

CAT_COLS = [
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
]

raw_cols = [
    c
    for c in projects_data.columns
    if c not in ("project_id", "hours_spent", "load_time_ms")
    and not c.endswith("_hours")
    and not c.endswith("_bucket")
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
            "ExtraTrees",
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
            "RandomForest",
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
            "HistGB_Smooth",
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
            "HistGB_Deep",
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
            "MLP_NeuralNet",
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
            "PowerLaw_Ridge",
            "nan_ok",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-1, 4, 25)),
            ),
        ),
    ]


X = build_features(projects_data[raw_cols])
cats_df = projects_data[CAT_COLS].fillna("missing").astype(str)

train_X, val_X, tr_cats, va_cats, train_y, val_y = (
    train_test_split(X, cats_df, y, random_state=1)
)
log_train_y = np.log1p(train_y)

# Leak-free TargetEncoder using KFold generator (zero FutureWarning!)
te_cv = KFold(n_splits=5, shuffle=True, random_state=1)
te = TargetEncoder(
    target_type="continuous", smooth="auto", cv=te_cv
)
train_X = train_X.copy()
val_X = val_X.copy()
te_names = [f"te_{c}" for c in CAT_COLS]
train_X[te_names] = te.fit_transform(tr_cats, log_train_y)
val_X[te_names] = te.transform(va_cats)

# Keep all meaningful features (>= 0.0008 importance)
selector = RandomForestRegressor(
    n_estimators=120, min_samples_leaf=3, n_jobs=-1, random_state=1
)
selector.fit(train_X.fillna(-1), log_train_y)
imp = pd.Series(
    selector.feature_importances_, index=train_X.columns
)
good_cols = imp[imp >= 0.0008].index.tolist()
print(f"Using {len(good_cols)} clean features")

X_tr = train_X[good_cols].to_numpy()
X_va = val_X[good_cols].to_numpy()
X_tr_fill = train_X[good_cols].fillna(-1).to_numpy()
X_va_fill = val_X[good_cols].fillna(-1).to_numpy()

sample_models = get_fold_models(42)
model_names = [name for name, _, _ in sample_models]
n_models = len(model_names)

kf = KFold(n_splits=5, shuffle=True, random_state=1)
oof_log = np.zeros((len(X_tr), n_models))
val_log = np.zeros((len(X_va), n_models))

for fold, (f_tr, f_va) in enumerate(kf.split(X_tr)):
    for m_idx, (name, mode, mdl) in enumerate(
        get_fold_models(42 + fold)
    ):
        if mode == "filled":
            mdl.fit(X_tr_fill[f_tr], log_train_y[f_tr])
            oof_log[f_va, m_idx] = mdl.predict(X_tr_fill[f_va])
            val_log[:, m_idx] += mdl.predict(X_va_fill) / 5.0
        else:
            mdl.fit(X_tr[f_tr], log_train_y[f_tr])
            oof_log[f_va, m_idx] = mdl.predict(X_tr[f_va])
            val_log[:, m_idx] += mdl.predict(X_va) / 5.0

for m_idx, name in enumerate(model_names):
    p = np.expm1(val_log[:, m_idx]).clip(0, 140.7)
    s = root_mean_squared_log_error(val_y, p)
    print(f"5-Fold {name:<15} -> RMSLE: {s:.4f}")

meta = RidgeCV(alphas=np.logspace(-2, 3, 25))
meta.fit(oof_log, log_train_y)

best_pred = np.expm1(meta.predict(val_log)).clip(0, 140.7)
rmsle = root_mean_squared_log_error(val_y, best_pred)
mae = mean_absolute_error(val_y, best_pred)

print("\nWeights:", np.round(meta.coef_, 3))
print(f"Stacked Ensemble -> RMSLE: {rmsle:.4f} | MAE: {mae:.2f}")
print(f"Finished in {time.time() - t0:.1f} seconds!")

# --- Generate 2-Panel Ship Screenshot (results_graph.png) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

ax1.scatter(
    val_y, best_pred, alpha=0.35, s=18, color="#059669", label="Projects"
)
diag = np.array([0.0, 140.7])
ax1.plot(diag, diag, "--", color="black", lw=1.4, label="Perfect (y = x)")
slope, intercept = np.polyfit(val_y, best_pred, 1)
x_line = np.linspace(0, 140.7, 100)
corr = np.corrcoef(val_y, best_pred).item(1)
ax1.plot(
    x_line,
    slope * x_line + intercept,
    color="#dc2626",
    lw=2.2,
    label=f"Trend (r = {corr:.2f})",
)
ax1.set_title(f"Actual vs. Predicted (RMSLE: {rmsle:.4f}, MAE: {mae:.2f})")
ax1.set_xlabel("Actual Reviewer-Approved Hours")
ax1.set_ylabel("Predicted Hours")
ax1.set_xlim(0, 145)
ax1.set_ylim(0, 145)
ax1.legend()
ax1.grid(True, alpha=0.3)

top12 = imp.nlargest(12).sort_values()
ax2.barh(top12.index, top12.values, color="#2563eb")
ax2.set_title("Top 12 Most Predictive Project Signals")
ax2.set_xlabel("Feature Importance")
ax2.grid(True, axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("results_graph.png", dpi=150)
print("Saved 2-panel chart to results_graph.png!")
