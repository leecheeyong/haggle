"""Model zoo: builders for diverse regressors on the shared feature views.

Every model is fitted inside a training fold only. The three views come from
`DualViewPipeline`:
  tree : pruned numeric + one-hot dummies, filled
  hgb  : numeric + locked native categorical dtypes
  qt   : numeric + target encodings (QT models add their own scaler)
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVR

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None


def _qt_pre(seed: int, n_quantiles: int = 100):
    return [
        SimpleImputer(strategy="median", add_indicator=True),
        QuantileTransformer(
            output_distribution="normal",
            n_quantiles=int(n_quantiles),
            random_state=seed,
        ),
    ]


DEFAULTS: dict[str, dict[str, Any]] = {
    "ExtraTrees": dict(
        n_estimators=250, min_samples_leaf=2, max_features=0.65,
        min_samples_split=2,
    ),
    "RandomForest": dict(
        n_estimators=300, min_samples_leaf=2, max_features=0.5,
        min_samples_split=2, max_depth=None,
    ),
    "HistGB_Native": dict(
        learning_rate=0.03, max_iter=500, max_leaf_nodes=31,
        min_samples_leaf=24, max_features=0.75, l2_regularization=2.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
    ),
    "HistGB_Deep": dict(
        learning_rate=0.02, max_iter=550, max_leaf_nodes=47,
        min_samples_leaf=15, max_features=0.6, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
        seed_offset=77,
    ),
    "KernelRidge": dict(alpha=0.5, gamma=0.004, n_quantiles=100),
    "SVR": dict(C=1.0, epsilon=0.1, gamma=0.004, n_quantiles=100),
    "KNN": dict(n_neighbors=25, weights="distance", p=2, n_quantiles=100),
    "Ridge": dict(alpha=1.0, n_quantiles=100),
    "MLP": dict(
        hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=3e-3,
        max_iter=400, early_stopping=True, n_iter_no_change=15,
        n_quantiles=100,
    ),
    "LGBM": dict(
        n_estimators=300, learning_rate=0.02, num_leaves=31,
        min_child_samples=40, subsample=0.7, colsample_bytree=1.0,
        reg_lambda=0.0, n_quantiles=100,
    ),
}

VIEWS = {
    "ExtraTrees": "tree",
    "RandomForest": "tree",
    "HistGB_Native": "hgb",
    "HistGB_Deep": "hgb",
    "KernelRidge": "qt",
    "SVR": "qt",
    "KNN": "qt",
    "Ridge": "qt",
    "MLP": "qt",
    "LGBM": "qt",
}


def view_of(name: str) -> str:
    return VIEWS[name]


def build(name: str, params: dict | None = None, seed: int = 42, n_jobs: int = 2):
    """Return a fresh unfitted estimator for `name`."""
    p = dict(DEFAULTS.get(name, {}))
    p.update(params or {})
    nq = int(p.pop("n_quantiles", 100))
    seed = seed + int(p.pop("seed_offset", 0))

    if name == "ExtraTrees":
        return ExtraTreesRegressor(n_jobs=n_jobs, random_state=seed, **p)
    if name == "RandomForest":
        return RandomForestRegressor(n_jobs=n_jobs, random_state=seed, **p)
    if name == "HistGB_Native":
        return HistGradientBoostingRegressor(random_state=seed, **p)
    if name == "HistGB_Deep":
        return HistGradientBoostingRegressor(random_state=seed, **p)
    if name == "KernelRidge":
        return make_pipeline(*_qt_pre(seed, nq), KernelRidge(kernel="laplacian", **p))
    if name == "SVR":
        return make_pipeline(*_qt_pre(seed, nq), SVR(kernel="rbf", **p))
    if name == "KNN":
        return make_pipeline(
            *_qt_pre(seed, nq), KNeighborsRegressor(n_jobs=n_jobs, **p)
        )
    if name == "Ridge":
        return make_pipeline(*_qt_pre(seed, nq), Ridge(**p))
    if name == "MLP":
        return make_pipeline(*_qt_pre(seed, nq), MLPRegressor(random_state=seed, **p))
    if name == "LGBM":
        if LGBMRegressor is None:
            raise RuntimeError("lightgbm not installed")
        p.setdefault("objective", "regression")
        p.setdefault("verbosity", -1)
        return make_pipeline(
            *_qt_pre(seed, nq),
            LGBMRegressor(n_jobs=n_jobs, random_state=seed, **p),
        )
    raise ValueError(f"unknown model {name}")


def fit_model(name: str, model, views, y):
    X_tree, X_hgb, X_qt = views
    v = view_of(name)
    if v == "tree":
        model.fit(X_tree.to_numpy(), y)
    elif v == "hgb":
        model.fit(X_hgb, y)
    else:
        model.fit(X_qt.to_numpy(), y)
    return model


def predict_model(name: str, model, views):
    X_tree, X_hgb, X_qt = views
    v = view_of(name)
    if v == "tree":
        return model.predict(X_tree.to_numpy())
    if v == "hgb":
        return model.predict(X_hgb)
    return model.predict(X_qt.to_numpy())
