# Predicting project hours — the `compare` model

The last live score for this folder was **0.7474 RMSLE** (lower is better),
before the tail change described below. It predicts `hours_spent` for Hack Club
projects from the repository and project clues in the CSV.

Four different models each make a guess, and the four guesses are averaged with
equal weight:

- **ExtraTrees** — two copies of a 160-tree randomised forest.
- **HistGradientBoosting with native categories** — five copies.
- **A deeper HistGradientBoosting** — five copies.
- **KernelRidge** with a Laplacian kernel — one copy, since it is deterministic.

The models are trained on `log(hours + 1)`, which stops the largest projects from
dominating the loss. Predictions are converted back to hours and clipped to the
range seen in training.

Each model gets a slightly different view of the same rows: one plain numeric
view, one view with native category columns, and one view with target-encoded
categories. Anything that uses `hours_spent` is fitted inside the training fold,
never on the rows being scored.

The bagging matters: it was worth more than any tuning. The two HistGB models
early-stop on a random slice of their training data, so a single run can wobble.
Averaging five copies with different seeds removes most of that wobble.

## What I changed

I changed **one thing**: the final prediction step now expands the tail.

The model is trained to minimise squared error in log space, so it naturally
shrinks unusual projects toward the middle. On held-out rows it over-predicts
small projects and badly under-predicts big ones:

| true hours | share of rows | RMSLE | mean prediction / actual |
|---|---:|---:|---:|
| under 10h | 66% | 0.58 | 1.36 |
| 10–30h | 25% | 0.57 | 0.77 |
| 30–100h | 7.2% | 1.07 | 0.42 |
| 100h+ | 1.3% | 1.73 | 0.22 |

The live score is about 0.75 while local cross-validation is about 0.65. The
most likely explanation is that the hidden 500 contain many more large projects
than the training mix. If so, the under-prediction of large projects is exactly
the thing to fix.

So `predict.py` now applies a mild, monotone expansion above about 10 hours:

```text
log1p(prediction) += 0.10 * max(0, log1p(prediction) - log(10))
```

In hours, that means a 30h guess becomes about 34h, a 60h guess becomes about
72h, and a 100h guess becomes about 126h. Predictions are still clipped to the
training range, so nothing goes above 140.7h. Small projects are unchanged, and
the adjustment is continuous at the threshold.

The two constants are at the top of `predict.py`:

```python
TAIL_THRESHOLD = 10.0
TAIL_EXPONENT = 0.10
```

Use `0.05` for a gentler push, or `0.15` for a stronger one.

## What I measured

The comparison uses the fixed evaluation splits: a 15% holdout that is never
used for decisions, and 10-fold cross-validation on the other 85%, repeated with
fold seeds 11, 22 and 33.

The fixed-split harness evaluates one copy of each model. The saved live bundle
uses bagging, so the absolute numbers here are not the live score — they are
only comparable to each other.

| check | before | after |
|---|---:|---:|
| fixed-split CV mean (seeds 11/22/33) | 0.65198 | **0.65168** |
| validation reweighted to 2.5× the 30h+ share | 0.75167 | **0.74161** |
| 100-row local sample (seen rows, optimistic) | 0.3661 | **0.3565** |

The random CV improves on all three seeds:

| fold seed | before | after |
|---|---:|---:|
| 11 | 0.65350 | 0.65328 |
| 22 | 0.65056 | 0.65014 |
| 33 | 0.65187 | 0.65161 |

The random gain is small (about 0.0003). The larger gain is on the shifted
validation, where the 30h+ share is artificially increased to mimic the hidden
set. That is the reason for the change, not the random CV number.

I also checked the bagged bundle on the 100-row local `test.csv`. Those rows are
in `train.csv`, so the score is optimistic, but the same tail bias appears and
the expansion lowers it from 0.3661 to 0.3565.

## How to run

The folder expects `train.csv` and `test.csv` in the working directory; the
grader supplies them. The dependencies are:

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

## The bundle was not retrained

`model_bundle.joblib` is unchanged. The tail expansion happens after the model
predicts, so the saved model and the training code are untouched. Only
`predict.py` differs from the version that scored 0.7474.

That makes the change easy to test and easy to undo. The change is in commit
`4bdfd8e`. To restore the previous prediction step, either set
`TAIL_EXPONENT = 0.0` in `predict.py`, or check out the previous version:

```bash
git checkout 8fb00ec -- predict.py
```

After that, the folder behaves exactly as it did for the 0.7474 run. Plain
`git checkout -- predict.py` will not undo it, because the expansion is now part
of HEAD.

## Caveat

This is a deliberate bet that the hidden set is tail-heavy. If it is, the change
should help. If the hidden set is not tail-heavy, the random CV result says the
change is roughly neutral, but a very different distribution could make it
slightly worse.

The honest next step is a live run. If it improves, keep it and consider a
dedicated large-project model. If it regresses, revert `predict.py` and the
0.7474 behaviour is restored.

## Files

- `train.py` — 10-fold CV, a random holdout check, bagged retrain, and `results_graph.png`.
- `predict.py` — loads the bundle, applies the tail expansion, writes predictions.
- `pipeline_utils.py` — feature engineering, the three views, and the four model definitions.
- `model_bundle.joblib` — the fitted bagged ensemble (unchanged by this change).
- `results_graph.png` — training diagnostics.
- `README.md` — this file.
