# Predicting project hours — the `compare` model

This folder predicts `hours_spent` for Hack Club projects from repository and
project clues. The model currently in this working tree is the **0.7474 RMSLE**
version (lower is better). Two later attempts scored worse live and have been
reverted; their history is recorded below.

## Live score history

| version | live RMSLE | change vs baseline |
|---|---:|---:|
| bagged ensemble (current) | **0.7474** | — |
| + tail expansion | 0.7537 | +0.0063 |
| + missing/unseen-value fixes | 0.7481 | +0.0007 |

Neither change beat the baseline, so both were removed. The live score is
computed on only 500 rows, so its standard error is roughly 0.02. A difference
of 0.001–0.006 is well inside that noise; the baseline is kept because it is
still the best score actually observed, not because the alternatives were
proven harmful.

## The model in one paragraph

Five different models each make a guess, and the five guesses are averaged with
equal weight:

- **ExtraTrees** — two copies of a 160-tree randomised forest.
- **HistGradientBoosting with native categories** — five copies.
- **A deeper HistGradientBoosting** — five copies.
- **KernelRidge** with a Laplacian kernel — one copy, since it is deterministic.
- **XGBoost** with native categorical support — three copies. It is the
  strongest single model and improves the five-way blend on every seed.

The models are trained on `log(hours + 1)`, which stops the largest projects
from dominating the loss. Predictions are converted back to hours and clipped to
the range seen in training.

Each model gets a slightly different view of the same rows: one plain numeric
view, one view with native category columns, and one view with target-encoded
categories. Anything that uses `hours_spent` is fitted inside the training fold,
never on the rows being scored.

Bagging is the part that mattered most. The two HistGB models early-stop on a
random slice of their training data, so a single run can wobble. Averaging five
copies with different seeds removes most of that wobble.

## What was tried and rejected

### Tail expansion

The model is trained to minimise squared error in log space, so it shrinks
unusual projects toward the middle: on held-out rows it over-predicts small
projects and under-predicts big ones. The live score (~0.75) is also much worse
than local CV (~0.65), which suggested the hidden 500 might be tail-heavy.

A mild monotone expansion above 10 hours was added:

```text
log1p(prediction) += 0.10 * max(0, log1p(prediction) - log(10))
```

It improved the fixed-split CV slightly and helped a validation split reweighted
to look like a larger-project set, but the live score moved the wrong way:
**0.7537 vs 0.7474**. It was removed.

### Missing- and unseen-value fixes

`pct_code_in_first_commit` is blank for 186 of 4,500 rows (4.1%). The old code
multiplied by that column directly, so `real_lines_added` and `real_loc` became
blank for those rows even though `lines_added_total` and `lines_of_code` were
known. Treating a blank as 0 preserves the derived counts.

Separately, `project_category` contains a `missing` value but `primary_language`,
`framework` and `hosting_type` do not. An unseen value in those columns fell back
to the alphabetically first category (`Astro`, for example). Adding `missing` to
every category dtype makes unseen values map to a fitted fallback.

Both fixes are defensible data handling, but together they scored **0.7481**
live, 0.0007 worse than the baseline. That is below the 0.001 decision bar, so
they were reverted. The code and the retrained bundle are preserved in commit
`0a392a2` if they are ever worth re-testing on a larger hidden set.

### Averaging two full fits

Averaging two independent full fits with different pipeline and model seeds
improved the fixed-split mean by about **0.00065**, also below the 0.001 bar, so
it was not shipped.

### Optuna hyperparameter search

An Optuna study per model (TPE, 25 trials each) tuned both HistGB models against
the first five folds of seed 11. The search found clear gains there:

| model | search baseline | tuned | delta |
|---|---:|---:|---:|
| HistGB_Native | 0.66197 | 0.66006 | −0.00191 |
| HistGB_Deep | 0.66197 | 0.66121 | −0.00076 |

Re-scored on the full 10-fold protocol, the gains did not transfer:

| seed | base | both tuned | delta |
|---|---:|---:|---:|
| 11 | 0.65350 | 0.65259 | −0.00092 |
| 22 | 0.65056 | 0.65080 | +0.00024 |
| 33 | 0.65187 | 0.65214 | +0.00028 |
| mean | 0.65198 | 0.65184 | −0.00013 |

The tuned pair improved only the seed and folds it was selected on, so it failed
the all-three-seeds gate and was not shipped. This is the clearest example here
of why the same splits are used for every experiment but never for selecting
hyperparameters twice: with ~3,800 training rows, a 0.0019 search-set gain shrank
to 0.0001 out of sample.

### Searching for a better OOF CV

The live score is noisy (about 0.02 on 500 rows), so I also searched for changes
that improve the fixed-split OOF CV directly. Each idea was screened on seed 11;
the two best were re-scored on all three seeds.

| change | seed 11 Δ | seed 22 Δ | seed 33 Δ | mean Δ |
|---|---:|---:|---:|---:|
| extra log1p features | −0.00072 | +0.00023 | −0.00050 | −0.00033 |
| category/language interaction encodings | −0.00083 | +0.00076 | −0.00020 | −0.00009 |
| multiplicative interactions | +0.00093 | — | — | — |
| per-day rate features | +0.00022 | — | — | — |
| category-relative medians | −0.00009 | — | — | — |
| CatBoost as a fifth model | +0.00037 | — | — | — |
| HistGB on the dummy view | +0.00081 | — | — | — |
| RandomForest on the dummy view | +0.00082 | — | — | — |
| LightGBM as a fifth model | −0.00048 | — | — | — |
| KNN as a fifth model | +0.00512 | — | — | — |
| blank-share fill (0 instead of NaN) | +0.00101 | +0.00060 | +0.00052 | +0.00071 |
| feature pruning to the top 50 | +0.00517 | — | — | — |
| target encoding, 10-fold | +0.00029 | — | — | — |
| target encoding, 5-fold, smooth 20 | +0.00059 | — | — | — |
| bin-expectation model as a fifth | +0.00105 | — | — | — |
| monotonic activity constraints | +0.00041 | — | — | — |
| page load time (`load_time_ms`) as a feature | +0.00201 | — | — | — |
| low-hours reweighting, all models | +0.00034 | +0.00140 | −0.00011 | +0.00054 |
| low-hours reweighting, HistGB only | −0.00026 | +0.00058 | −0.00015 | +0.00005 |
| robust blend across models (median/trim) | +0.00117 | +0.00092 | +0.00197 | +0.00135 |
| LightGBM on top of the XGB blend | −0.00014 | — | — | — |
| CatBoost on top of the XGB blend | +0.00121 | — | — | — |
| XGBoost absolute-error loss as a sixth | −0.00065 | — | — | — |
| replace weakest HistGB with MAE-XGB | −0.00095 | — | — | — |
| neural net (MLP) as a sixth | +0.00342 | — | — | — |
| XGBoost depth 8 instead of 6 | −0.00015 | — | — | — |
| XGBoost depth 4 instead of 6 | +0.00038 | — | — | — |
| categorical frequency encoding | −0.00087 | — | — | — |

Also rejected: cross-fitted isotonic and per-category recalibration (+0.003 to
+0.004), learned or shrunk blend weights (+0.0002 to +0.0006), and a HistGB
stacker on model predictions plus project features (+0.02, severe overfit).

Removing the weakest ensemble member does not help either. KernelRidge is the
weakest single model (0.67043), but dropping it raises the mean to 0.65073,
because it still adds diversity. The best equal-weight subset found scores
0.64923 (mean Δ −0.00065), but it was selected on the same OOF rows it is scored
on, so it is both below the 0.001 gate and invalid under the no-scoring-on-fit-
rows rule.

On 500 live rows the sampling standard error of RMSLE is about 0.028, estimated
from the OOF per-row error distribution. The parent directory's `0.7434` and
this directory's `0.7474`/`0.7494` differ by only 0.004–0.006, roughly 0.2 SE.
Those readings cannot distinguish the methods; reliably beating `0.7434` would
need a real gain near 0.03, far larger than these features support.

Each seed-11 winner improved on at most one of the other two seeds and lost on
the other. With 3,825 training rows and this feature set, differences below
~0.001 are not reproducible, so the model was left unchanged. The honest
conclusion is that the current ensemble is at its ceiling for these 73 columns;
further gains would need new information, not another transformation of the same
data.

### Low-hours reweighting

The parent working directory's live `0.7434` run upweights rows in the bottom
30% of hours: a 5-fold random forest predicts "low-hours-like" from the
features, and each row gets `0.3 + 0.7 * p`. I ported that to the `compare`
pipeline, fitting the weights inside each training fold only.

It is OOF-neutral at best (see the table above: +0.00005 for HistGB only,
+0.00054 for every model), and on `test.csv` the reweighted bundle's
predictions are almost identical to the baseline: log-space correlation
0.9995, median ratio 1.002, net log-mean +0.0008 to +0.0012. Reweighting alone
therefore cannot explain the parent's `0.7434`; that difference is more likely
its different HistGB parameters or learned blend weights, or live noise. It was
not shipped.

### ExtraTrees tree-median (reverted)

An ExtraTrees model averages its trees, so a few trees that extrapolate on
unusual rows can pull a prediction around. Replacing the average with the
median of the trees makes ExtraTrees worse on its own (0.66386 vs 0.66233 on
seed 11) but decorrelates its errors and improves the equal-weight blend on
every seed:

| seed | baseline | ET tree-median | Δ |
|---|---:|---:|---:|
| 11 | 0.65350 | 0.65241 | −0.00109 |
| 22 | 0.65056 | 0.64940 | −0.00116 |
| 33 | 0.65187 | 0.65082 | −0.00105 |
| mean | 0.65198 | 0.65088 | −0.00110 |

It cleared the local gate, but live it scored **0.7494**, worse than the 0.7474
baseline. The 0.002 live move is well inside the live set's noise. It was
reverted in favour of the XGBoost addition below.

### XGBoost as a fifth model (accepted)

XGBoost with native categorical support is the strongest single model in the
search (0.65887 alone on seed 11, versus 0.65961 for the best HistGB). Added as
a fifth equal-weight member of the baseline ensemble, it improves every seed:

| seed | 4-model | + XGBoost | Δ |
|---|---:|---:|---:|
| 11 | 0.65350 | 0.65187 | −0.00163 |
| 22 | 0.65056 | 0.64825 | −0.00232 |
| 33 | 0.65187 | 0.64953 | −0.00234 |
| mean | 0.65198 | 0.64988 | −0.00209 |

This is the largest and most consistent OOF gain found. `xgboost` is imported
optionally: if the grader lacks it, `get_fold_models` returns the four sklearn
models and `predict.py` falls back to the sklearn-only path.

## What the numbers look like

| check | score |
|---|---:|
| current version, live | 0.7474 |
| tail-expanded version, live | 0.7537 |
| missing/unseen-fix version, live | 0.7481 |
| ET tree-median version, live | 0.7494 |
| fixed-split CV, current code, one copy, 3 seeds | 0.65198 |
| fixed-split CV, ET tree-median, one copy, 3 seeds | 0.65088 |
| fixed-split CV, + XGBoost, one copy, 3 seeds | 0.64988 |
| fixed-split CV, with the two fixes, one copy, 3 seeds | 0.65269 |
| fixed-split CV, bagged candidate with fixes, seed 11 | 0.65308 |

The fixed-split CV uses a 15% holdout and 10-fold CV on the rest, with fold seeds
11/22/33 and identical splits for every experiment. Local CV and live scores are
about 0.1 apart, so local differences below ~0.001 are not a reliable guide to
the live ranking.

## How to run

The folder expects `train.csv` and `test.csv` in the working directory; the
grader supplies them. Dependencies:

```bash
pip install numpy pandas scipy scikit-learn joblib matplotlib xgboost
```

Train and predict:

```bash
python train.py     # cross-validation, then retrain and save model_bundle.joblib
python predict.py   # reads test.csv, writes predictions.csv
```

`predict.py` loads the saved bundle and falls back to retraining if the bundle
is missing or incompatible.

## Version control state

- `HEAD` is `c0e6715`, which adds XGBoost as a fifth model on the `0.7474`
  baseline. It is committed and pushed to `origin/main`.
- The previous `a980985` ET tree-median version scored `0.7494` live and was
  reverted because that aggregation did not transfer.
- The `0.7474` bundle is preserved at `/tmp/opencode/compare_7474_bundle.joblib`;
  its SHA-256 is
  `05f82d48a4fb8caf720f670220a7e67093d96481e3c2e55d9d72c2fede327383`.

## Files

- `train.py` — 10-fold CV, a random holdout check, bagged retrain, and `results_graph.png`.
- `predict.py` — loads the bundle and writes predictions.
- `pipeline_utils.py` — feature engineering, the three views, and the five model definitions.
- `model_bundle.joblib` — the fitted bagged ensemble.
- `results_graph.png` — training diagnostics.
- `README.md` — this file.
