"""compare2's other idea: bag several seeds per member and average them.

compare2 retrains the final bundle with 5 seeds for each HistGB, 2 for
ExtraTrees and 1 for the deterministic KernelRidge. That is variance reduction
at prediction time, so we can only measure it by actually refitting. Each member
is wrapped so the ensemble still gives one equal vote per member.
"""

from __future__ import annotations

import numpy as np

from final_pipeline_utils import (  # noqa: F401
    CAT_COLS,
    EXCLUDED_COLS,
    HOURS_CAP,
    DualViewPipeline,
    learn_blend_weights,
    rmsle_log,
)
from final_pipeline_utils import get_fold_models as _base_models

BAG = {"ExtraTrees": 2, "HistGB_Native": 5, "HistGB_Deep": 5, "KernelRidge": 1}


class Bagged:
    """Fit n copies with different random_state and average their predictions."""

    def __init__(self, factory, n, kind):
        self.factory = factory
        self.n = n
        self.kind = kind

    def fit(self, X, y, **kw):
        self.models = []
        for i in range(self.n):
            m = self.factory(i)
            if self.kind == "hgb":
                m.fit(X, y)
            else:
                m.fit(X.to_numpy() if hasattr(X, "to_numpy") else X, y)
            self.models.append(m)
        return self

    def predict(self, X):
        X = X.to_numpy() if hasattr(X, "to_numpy") else X
        return np.mean([m.predict(X) for m in self.models], axis=0)


def get_fold_models(seed):
    out = []
    for name, view_type, model in _base_models(seed):
        n = BAG.get(name, 1)
        if n == 1:
            out.append((name, view_type, model))
            continue
        # Rebuild a fresh instance per copy with a distinct seed.
        if name == "ExtraTrees":
            from sklearn.ensemble import ExtraTreesRegressor

            factory = lambda i, s=seed: ExtraTreesRegressor(  # noqa: E731
                n_estimators=160,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=2,
                random_state=s + 1009 * i,
            )
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor

            params = model.get_params()
            base_seed = int(params.get("random_state", seed))
            factory = lambda i, p=params, s=base_seed: HistGradientBoostingRegressor(  # noqa: E731
                **{**p, "random_state": s + 1009 * i}
            )
        out.append((name, view_type, Bagged(factory, n, view_type)))
    return out
