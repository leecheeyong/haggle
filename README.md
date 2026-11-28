# Project Review Hours Prediction

## Overview
Predict `hours_spent` (capped at 140.7) for GitHub/Hack Club-style projects using **out-of-sample generalization** (lowest RMSLE), not memorization of `train.csv`. The pipeline trains offline in `train.py` and infers from a saved `model_bundle.joblib` in `predict.py`.

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train offline (10-Fold CV on 100% of train.csv, saves model_bundle.joblib + results_graph.png)
python train.py

# 3. Infer on test.csv -> predictions.csv (loads model_bundle.joblib, < 3 s typical; falls back to retraining if the bundle is unavailable/incompatible)
python predict.py
```

`predict.py` reads `test.csv` (columns selected dynamically from `test_df.columns`; `project_id` excluded) and writes `predictions.csv` with columns `project_id,hours_spent`. Train-only label columns (`log_hours`, `hours_bucket`) are never referenced in `predict.py` and are stripped from training features inside `train.py`.

## Feature Engineering & Multi-View Architecture
Shared in `pipeline_utils.py`, applied strictly inside each CV fold (no pre-fold leakage):

- **Boolean normalization:** 17 boolean columns explicitly mapped via `{True/False/"True"/"False"/"true"/"false"/1/0}` so bool/object/str/int behave identically on 20-row and 500-row test files (fixes the `get_dummies` trap).
- **Target encoding:** `primary_language`, `framework`, `hosting_type`, `project_category` via `TargetEncoder` with internal 5-Fold cross-fitting (`try cv=KFold(...)` / `except cv=5`); unseen test categories map to a fitted fallback.
- **Domain features:** commit authenticity (`steady_work`, `real_lines_added`, `non_spike_lines`, `sustained_effort`, `authentic_loc`), clone/template/AI discounts, repo architecture ratios, game/custom-art effort, missingness flags (`has_git_history`, `has_readme`, `has_live_site`), log1p transforms of skewed counts.
- **Group medians:** `lines_of_code`, `asset_size_mb`, `steady_work` vs `project_category` fold-median (unseen categories → global fold median).
- **Three views per fold:** `X_tree` (pruned numeric + one-hot, median-filled), `X_hgb` (numeric + native categorical dtypes for HistGB/CatBoost), `X_qt` (numeric + target encodings for QuantileTransformer models).

## Model Zoo & Blending
Six regularized models in `log1p` space: `ExtraTreesRegressor`, `HistGradientBoostingRegressor` (native + deep), `CatBoostRegressor`, `QuantileTransformer+RidgeCV`, `QuantileTransformer+MLPRegressor`, `QuantileTransformer+SVR(rbf)`. Ensemble weights are learned on OOF log1p predictions via **non-negative convex optimization** (`w >= 0, sum(w) == 1`, `scipy.optimize.minimize`) so the blend never overshoots base models on unseen data. Final prediction: `np.expm1(blend).clip(min_h, 140.7)`.

## Validation Progression
- Baseline 10-Fold OOF RMSLE: `0.65591`
- Final 10-Fold OOF RMSLE: **`0.65294`**
- Holdout (`random_state=1`) RMSLE: `0.64001` | MAE: `6.14`
