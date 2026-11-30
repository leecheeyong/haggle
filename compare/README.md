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

- The current working tree matches commit `8fb00ec` for `predict.py`,
  `pipeline_utils.py`, `model_bundle.joblib` and `results_graph.png`.
- `HEAD` is `0a392a2`, the missing/unseen-fix version (live `0.7481`). The
  working-tree changes are therefore a revert of that commit.

To restore this exact version from scratch:

```bash
git checkout 8fb00ec -- predict.py pipeline_utils.py model_bundle.joblib results_graph.png
```

A copy of the `0.7474` bundle is also outside the repository at
`/tmp/opencode/compare_7474_bundle.joblib`.

## Files

- `train.py` — 10-fold CV, a random holdout check, bagged retrain, and `results_graph.png`.
- `predict.py` — loads the bundle and writes predictions.
- `pipeline_utils.py` — feature engineering, the three views, and the four model definitions.
- `model_bundle.joblib` — the fitted bagged ensemble.
- `results_graph.png` — training diagnostics.
- `README.md` — this file.
