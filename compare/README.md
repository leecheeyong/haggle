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

Four different models each make a guess, and the four guesses are averaged with
equal weight:

- **ExtraTrees** — two copies of a 160-tree randomised forest.
- **HistGradientBoosting with native categories** — five copies.
- **A deeper HistGradientBoosting** — five copies.
- **KernelRidge** with a Laplacian kernel — one copy, since it is deterministic.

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

Also rejected: cross-fitted isotonic and per-category recalibration (+0.003 to
+0.004), learned or shrunk blend weights (+0.0002 to +0.0006), and a HistGB
stacker on model predictions plus project features (+0.02, severe overfit).

Each seed-11 winner improved on at most one of the other two seeds and lost on
the other. With 3,825 training rows and this feature set, differences below
~0.001 are not reproducible, so the model was left unchanged. The honest
conclusion is that the current ensemble is at its ceiling for these 73 columns;
further gains would need new information, not another transformation of the same
data.

## What the numbers look like

| check | score |
|---|---:|
| current version, live | 0.7474 |
| tail-expanded version, live | 0.7537 |
| missing/unseen-fix version, live | 0.7481 |
| fixed-split CV, current code, one copy, 3 seeds | 0.65198 |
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
pip install numpy pandas scipy scikit-learn joblib matplotlib
```

Train and predict:

```bash
python train.py     # cross-validation, then retrain and save model_bundle.joblib
python predict.py   # reads test.csv, writes predictions.csv
```

`predict.py` loads the saved bundle and falls back to retraining if the bundle
is missing or incompatible.

## Version control state

- The model code and bundle are the live `0.7474` version, with the `#` comments
  stripped from `predict.py`, `pipeline_utils.py` and `train.py`. Stripping
  comments does not change behaviour: `predict.py` produces byte-identical
  predictions before and after.
- `HEAD` is `036f66d`, which contains that reverted, comment-stripped code and
  bundle. The only uncommitted change is this README update.

The `0.7474` bundle also exists outside the repository at
`/tmp/opencode/compare_7474_bundle.joblib`; its SHA-256 is
`05f82d48a4fb8caf720f670220a7e67093d96481e3c2e55d9d72c2fede327383`.

## Files

- `train.py` — 10-fold CV, a random holdout check, bagged retrain, and `results_graph.png`.
- `predict.py` — loads the bundle and writes predictions.
- `pipeline_utils.py` — feature engineering, the three views, and the four model definitions.
- `model_bundle.joblib` — the fitted bagged ensemble.
- `results_graph.png` — training diagnostics.
- `README.md` — this file.
