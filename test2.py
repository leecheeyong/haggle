"""Predict hours_spent (metric: RMSLE).
Usage:  python solution.py          (needs train.csv in the current folder)
        python solution.py --cv     (also print a cross-validation score; slower)
If test.csv is there too, writes predictions.csv. Without it, prints the CV score.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import (BaggingRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer

LABELS = ["hours_spent", "log_hours", "hours_bucket"]   # never use as features

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv") if os.path.exists("test.csv") else None
raw = train.drop(columns=["project_id"] + LABELS)
# Category lists come from train only. Missing or unseen values become -1.
CATS = {c: sorted(raw[c].dropna().unique()) for c in raw
        if not pd.api.types.is_numeric_dtype(raw[c])}
RATIOS = [("lines_of_code", "num_commits"), ("lines_added_total", "num_commits"),
          ("lines_added_total", "active_commit_days"), ("num_commits", "active_commit_days"),
          ("active_commit_days", "project_span_days"), ("lines_of_code", "num_source_files"),
          ("max_lines_in_one_commit", "lines_added_total"),
          ("lines_deleted_total", "lines_added_total"), ("lines_of_code", "lines_added_total")]

def features(df):
    X = df[raw.columns].copy()
    for c, values in CATS.items():
        X[c] = pd.Categorical(X[c], categories=values).codes
    X = X.astype(float)
    for a, b in RATIOS:
        X[f"{a}_per_{b}"] = X[a] / (X[b] + 1)
    X["n_missing"] = df[raw.columns].isna().sum(axis=1)
    return X

def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))

def scaled(model):   # kernel and neural models need filled, well-scaled inputs
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         FunctionTransformer(signed_log),
                         QuantileTransformer(output_distribution="normal", n_quantiles=500,
                                             random_state=0), model)

def models():
    return [
        HistGradientBoostingRegressor(learning_rate=0.02, max_iter=600, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, max_features=0.7, random_state=0),
        RandomForestRegressor(n_estimators=400, min_samples_leaf=3, max_features=0.33,
            n_jobs=-1, random_state=0),
        make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
            GradientBoostingRegressor(loss="huber", alpha=0.9, learning_rate=0.02,
                n_estimators=700, max_depth=4, subsample=0.7, min_samples_leaf=10,
                max_features=0.6, random_state=0)),
        scaled(KernelRidge(kernel="laplacian", alpha=0.5, gamma=0.008)),
        scaled(BaggingRegressor(MLPRegressor(hidden_layer_sizes=(64,), alpha=2.0,
            max_iter=600, random_state=0), n_estimators=5, bootstrap=False,
            max_features=0.9, random_state=0)),
    ]

def fit_predict(X, y, X_new):    # equal-weight blend, in log1p space
    pred = np.mean([m.fit(X, y).predict(X_new) for m in models()], axis=0)
    return pred.clip(0)

X = features(train)
y = np.log1p(train["hours_spent"].to_numpy())   # RMSE on this == RMSLE on hours

if "--cv" in sys.argv or test is None:
    oof = np.zeros(len(y))
    for i, (tr, va) in enumerate(KFold(10, shuffle=True, random_state=0).split(X)):
        oof[va] = fit_predict(X.iloc[tr], y[tr], X.iloc[va])
        print(f"fold {i + 1}: {np.sqrt(np.mean((oof[va] - y[va]) ** 2)):.4f}", flush=True)
    print(f"CV RMSLE: {np.sqrt(np.mean((oof - y) ** 2)):.4f}")

if test is None:
    print("no test.csv found, so no predictions were written")
else:
    hours = np.expm1(fit_predict(X, y, features(test)))
    pd.DataFrame({"project_id": test["project_id"], "hours_spent": hours}).to_csv(
        "predictions.csv", index=False)
    print("wrote predictions.csv")

aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa