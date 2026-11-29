# Hours-spent model: what I changed and what I found

## Recommendation

Use the **4-model equal-weight ensemble**: ExtraTrees, two
HistGradientBoosting models (native categoricals, and a deeper variant), and a
laplacian KernelRidge on quantile-transformed features. Unseen categories map to
a fitted `missing` category.

It is the only change that met the pre-agreed bar: it beat the old model on all
three CV seeds and by more than 0.001 on average. It is also simpler and much
faster than the old 7-model blend (no CatBoost/SVR/MLP, no fitted blend weights),
and the saved bundle now actually loads instead of silently retraining.

One caveat up front: on the single 15% holdout the two models are statistically
tied, with the new one 0.0006 *worse*. That is within noise and the holdout is
too small to resolve a 0.001 difference, so it neither confirms nor rejects the
change. I am not switching based on it, because switching after seeing the
holdout would break the protocol we set.

After that decision I ran a second search wave — Optuna tuning of every member,
a wider 8-model zoo, fitted and greedy blend weights, a nonlinear meta-stack,
tail sample weighting, and an extra feature. The best result was an equal-weight
average with ExtraTrees and HistGB_Native tuned, at 0.65146 versus 0.65198: a
0.00052 gain that wins on all three seeds but is still below the 0.001 bar.
Tuning the other members did not survive averaging (details below), so the
recommendation is unchanged.

## Results

Fixed 10-fold CV on the 85% development split, same splits for every run:

| model | seed 11 | seed 22 | seed 33 | mean |
|---|---:|---:|---:|---:|
| old 7-model blend (ff450fc) | 0.65510 | 0.65098 | 0.65353 | 0.65320 |
| **4-model equal weight** | 0.65350 | 0.65056 | 0.65187 | **0.65198** |
| 4 models, 2 seeds each | 0.65342 | 0.65049 | 0.65154 | 0.65182 |
| + MAE / quantile-0.8 members | 0.65455 | 0.65004 | 0.65297 | 0.65252 |
| drop unstable features | 0.65656 | 0.65509 | 0.65580 | 0.65581 |
| + LightGBM + XGBoost (seed 11 only) | 0.65434 | - | - | - |
| + CatBoost (seed 11 only) | 0.65435 | - | - | - |

Paired bootstrap of the improvement: -0.0016 [-0.0030, -0.0003] on seed 11,
-0.0004 [-0.0023, +0.0016] on seed 22, -0.0017 [-0.0028, -0.0005] on seed 33.
Seed 22 is a tie; the other two are small but real.

One-shot holdout (675 rows, never used for any decision):

| model | RMSLE | bootstrap 95% CI |
|---|---:|---|
| old 7-model blend | 0.67645 | [0.6348, 0.7173] |
| 4-model equal weight | 0.67709 | [0.6354, 0.7183] |

Paired difference +0.00064, 95% CI [-0.00259, +0.00386], P(new better) = 0.35.
In plain terms: a coin flip on this sample.

## Why local CV (~0.65) is about 0.1 better than the live score (~0.75)

Not one bug, most likely a harder sample:

- **Not duplicate leakage.** Only 22 exact duplicate groups (44 rows). Keeping
  duplicates in the same fold changes CV from 0.65350 to 0.65378. Negligible.
- **Unseen groups cost ~0.04.** Holding out whole `project_category`,
  `hosting_type` or `primary_language` groups gives 0.689, 0.697 and 0.695.
  Random CV lets the model see every category, so it is optimistic if the hidden
  500 contain categories or mixes the training set does not.
- **Large projects dominate the error.** Error by true hours: 0.58 for <10h,
  0.57 for 10-30h, 1.06 for 30-100h, 1.73 for 100+h. A hidden set with roughly
  twice the share of 30h+ projects would score about 0.71-0.72, close to 0.75.
- **0.1 is not sampling noise.** On 500 rows the standard error of RMSLE is about
  0.02, so a 0.1 gap is roughly five standard errors. Something about the hidden
  sample really is different.
- **A real bug made the old submission worse than it looked.** The committed
  `model_bundle.joblib` referenced a function that no longer exists
  (`pipeline_utils.clip_std`), so `predict.py` fell back to retraining on every
  run. That is fixed: the bundle was regenerated and tested from a clean folder.

I cannot see the hidden 500, so the composition explanation is a hypothesis, not
a proven cause.

## What did not help (logged in `experiments.csv`)

- **Extra models**: LightGBM, XGBoost, CatBoost, MAE loss, quantile-0.8 loss.
  None improved the blend; CatBoost/LGBM/XGB were also 2-6x slower.
- **Tuning**: random search inside training folds only. Defaults won for
  XGBoost and CatBoost; the best LightGBM setting still did not beat the
  existing members.
- **Dropping unstable features** (stars, forks, author history, hosting and
  live-site fields): 0.65581, clearly worse. Rejected.
- **Ridge / non-negative ridge stacking**: 0.65185 vs 0.65198 for equal weights.
  A 0.0001 gain does not justify fitted blend weights.
- **Calibration**: cross-fitted affine was ~0.0004 better, isotonic and
  piecewise worse. All below the 0.001 bar.
- **Seed averaging** (two seeds per model): 0.65182, a 0.00016 gain. Below the
  bar, so keep the simpler single-seed version.

### Second search wave (tuning + wider model zoo + stacking)

- **Optuna tuning** (5-16 trials per model, two inner folds, defaults enqueued as
  trial 0): kept only configs that beat their default by more than 0.0008.
  HistGB_Native improved 0.67430 -> 0.66716 on inner CV, SVR 0.74771 -> 0.71159,
  KernelRidge 0.68061 -> 0.67902, ExtraTrees 0.66239 -> 0.66057. HistGB_Deep
  kept its default.
- **Wider zoo** (8 models: ExtraTrees, RandomForest, two HistGB variants,
  KernelRidge, SVR, KNN, Ridge): best single models were HistGB_Native 0.66008
  and HistGB_Deep 0.65890, but adding any of the extras to the average hurt.
  Averaging all eight equal-weight gives 0.65999.
- **Does tuning help the average?** Only partly, and only for two members:

  | tuned members kept in the average | mean CV |
  |---|---:|
  | none (eq4) | 0.65198 |
  | ExtraTrees + HistGB_Native | **0.65146** |
  | HistGB_Native only | 0.65163 |
  | ExtraTrees only | 0.65182 |
  | KernelRidge only | 0.65299 |
  | all four | 0.65376 |

  Tuned ExtraTrees and HistGB_Native each improve the blend, and together give
  0.00052 on all three seeds. Tuned KernelRidge is better on its own but makes
  the blend worse: its errors become slightly more correlated with the tree
  members (0.958 -> 0.961). Tuned HistGB_Deep duplicated HistGB_Native's winning
  config, so it added a near-copy rather than diversity. This is the clearest
  lesson from the tuning work: per-model CV gains do not transfer to a blend.
- **Fitted blend weights** on the wider zoo: cross-fitted ridge stack 0.65323
  (untuned zoo); on the tuned two-member set ridge weights give 0.65143 versus
  0.65146 for equal weights. Fitted weights buy nothing, and per-fold weights
  swing (negative ExtraTrees weight, intercept -0.05), so equal weights stay.
- **Greedy (Caruana) weights**: 0.65429, worse than plain averaging.
- **Nonlinear meta-stack** (HistGB on base predictions): 0.66199; with raw
  features added, 0.66510. Both clearly worse.
- **Adding cached CatBoost / SVR / MLP / Ridge OOF predictions**: best variant
  0.65175 (eq4 + MLP, ridge weights), a 0.00023 gain, within noise.
- **Upweighting the 30h+ tail** (sample weights 1+alpha for big projects, since
  RMSLE is dominated by them): 0.65492 at alpha=1 and 0.65739 at alpha=2 versus
  0.65350 unweighted. The tail gets worse, not better — rejected.
- **`load_time_ms` as a feature**: 0.65551 vs 0.65350. Every member got worse.
  It is 30% missing and only weakly related to hours — rejected.

## How to run

```bash
cd experiments/final_submission
pip install -r requirements.txt
python train.py      # ~40 s, writes model_bundle.joblib
python predict.py    # reads test.csv, writes predictions.csv
```

`predict.py` loads the bundle and falls back to retraining from `train.csv` if
the bundle is missing or incompatible. Verified end-to-end in a clean temp
folder, including the fallback path.

## Files

- `experiments/experiments.csv` - all runs, including failures and stress tests.
- `experiments/final_submission/` - final `train.py`, `predict.py`,
  `pipeline_utils.py`, pinned `requirements.txt`, `model_bundle.joblib`.
- `experiments/package_versions.json` - exact installed versions.
- `experiments/final_holdout.py` - the one-shot holdout script.
- `experiments/common.py` - fixed splits, CV loop, cross-fitted blend scoring.

## Honest summary

The new model is a small, real improvement over the old one on repeated CV, and
a large simplification operationally. It will probably not move the live score
much: the 0.1 gap between local and live is a data-shift problem, and no model
change here addresses it. If the hidden 500 really do contain more large or
unseen-category projects, expect something near 0.75 again.
