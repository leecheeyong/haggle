# Project Review Hours Prediction

Predict `hours_spent` (reviewer-approved hours) for Hack Club projects from
repository, README, asset and live-site features.

## How to run

```bash
pip install -r requirements.txt

# Fit the final model on all of train.csv and save model_bundle.joblib
python train.py

# Read test.csv and write predictions.csv
python predict.py
```

`predict.py` loads `model_bundle.joblib`. If the bundle is missing or cannot be
loaded (for example, a different Python/pickle version), it retrains the same
model from `train.csv` before predicting.

## Model

An equal-weight average of four models trained on `log1p(hours_spent)`:

1. ExtraTreesRegressor
2. HistGradientBoostingRegressor (native categorical features)
3. HistGradientBoostingRegressor (deeper variant)
4. QuantileTransformer + laplacian KernelRidge

All preprocessing (target encoding, group medians, feature selection) is fitted
inside the training data only. Predictions are converted back with `expm1` and
clipped to the observed range. The blend uses fixed equal weights, so there is
no blend/stacking step fitted on evaluation rows.

`project_id`, `hours_spent`, `log_hours` and `hours_bucket` are never used as
features. Unseen hidden-test categories are mapped to a fitted `missing`
category instead of an arbitrary first category.

## Validation

The fixed evaluation used a 15% holdout (never used for decisions) and 10-fold
stratified CV on the other 85%, with fold seeds 11, 22 and 33. See
`../report.md` for the plain-language summary and `../experiments.csv` for the
full log of every run, including failures.
