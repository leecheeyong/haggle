# Guessing how many hours a project took

This folder predicts `hours_spent` for Hack Club projects. You give it
`test.csv`; it writes `predictions.csv` with one guessed number of hours per
project.

This file explains the idea in plain language. The detailed experiment write-up
is in `experiments/report.md`.

## The one-sentence version

Four different models each make a guess, we average the guesses, and we ask the
two noisiest models several times so their answers settle down.

## The problem

A project's CSV row is mostly clues: how many commits it has, how many lines of
code, how long the README is, whether it has images or audio, what language and
category it is, and so on. None of these is the answer. They are just hints.

The hard part is that two projects with similar counts can take very different
amounts of time. A big dump of generated code can look like months of work; a
small hand-built project can take just as long. So the model has to learn which
clues actually mean "this took a while".

## Step 1: turn the row into better clues

The raw counts are a rough start, so we add some extra columns that describe
effort more honestly:

- **Ignore the template dump.** Many projects start with one huge commit copied
  from a starter template. We subtract that commit so it does not inflate the
  line count.
- **Ignore the single biggest spike.** One giant commit can hide the rest of the
  work. We also keep a version with that spike removed.
- **Look for steady work.** Columns like `steady_work` and `commit_consistency`
  try to tell a project built over several weeks apart from one generated in an
  afternoon.
- **Use ratios, not just totals.** Lines per file, commits per file, branches per
  commit. Otherwise the model just learns "bigger numbers mean more hours".
- **Count the art.** For games and visual projects, the number and size of
  images, sounds and 3D models say more than the line count.
- **Notice what is missing.** No git history, no README, or no live site is
  itself a clue, so those become simple yes/no columns.

One rule matters more than any of these: **the model never learns from the answer
for the project it is guessing.** A few clues are averages of past hours (for
example, "projects in this category usually take X hours"). Those averages are
calculated only from the training rows in the current fold, never from the rows
being scored. That is why the code has a separate "fit" step and "apply" step
instead of one big fit.

If the hidden test set contains a language or category the training set never
saw, it is treated as "missing" rather than being forced into a random category.

## Step 2: three copies of the table

Different models prefer different layouts, so each fold builds three versions of
the same rows:

| copy | what it looks like | who uses it |
|---|---|---|
| plain numbers | numbers plus categories turned into 0/1 columns | ExtraTrees |
| native categories | numbers plus category columns left as categories | the two HistGB models |
| smoothed numbers | numbers scaled to even ranges plus category averages | KernelRidge |

This costs a little memory but lets each model work in the format it handles
best.

## Step 3: four models with different personalities

1. **ExtraTrees** — a large group of randomised decision trees. It is good at
   sharp cut-offs and messy counts, and it does not care about scale.
2. **HistGradientBoosting with native categories** — boosted trees that can split
   directly on "language = Python" or "category = game". Usually the strongest
   single model here.
3. **HistGradientBoosting, deeper version** — same family, but deeper and with a
   different learning rate. It makes different mistakes, which is exactly why it
   is included.
4. **KernelRidge** — a smooth mathematical model, not a tree. It is the odd one
   out on purpose: when the tree models all agree on something wrong, this one
   often does not.

All four are trained on `log(hours + 1)` instead of raw hours. That compresses
the huge values, so a 140-hour project does not drown out a 5-hour project. The
score used by the competition also cares about relative error, so this is the
natural scale.

## Step 4: ask the noisy models more than once

The two HistGB models use a random slice of their training data to decide when to
stop. On a few thousand rows, that random slice can move the answer noticeably.
So we train five copies of each with different random seeds and average the five
answers. ExtraTrees gets two copies; KernelRidge has no randomness, so one copy
is enough.

This is called **bagging**. It does not teach the model anything new. It just
stops the same model from wobbling between runs, and it was worth about 0.0013
score — more than any tuning we tried.

## Step 5: average, do not over-think the weights

The four models get equal weight: 25% each. We tried letting a computer fit the
best weights, forcing the weights to be positive, picking models one at a time,
and training a small model to combine them. All of those either tied or did
worse.

The reason is that the four models already make very similar mistakes (their
errors correlate around 0.96–0.99). When that happens, fitted weights mostly
chase noise in the validation data. A plain average is simpler and more honest:
nothing is tuned on the rows used to judge it.

## Step 6: turn the guess back into hours

The models predict in log space, so we undo the log and get hours back. We then
clip the result to the range seen in training: at least the smallest observed
value, and at most 140.7 hours. The cap is the largest value in the data; the
floor stops a confidently wrong model from predicting zero or negative time.

## How well it does

We used a fixed 15% holdout and 10-fold cross-validation on the other 85%,
repeated with three different fold seeds. Every experiment used the same splits,
so the numbers are comparable. Lower is better.

| model | average score |
|---|---:|
| old 7-model blend with fitted weights | 0.65320 |
| this 4-model blend, one copy of each | 0.65198 |
| **this 4-model blend, with bagging (the submission)** | **0.65070** |

The bagged version wins on all three seeds. It is about 0.0025 better than the
old blend and 0.0013 better than the same four models without bagging.

We also tried a lot of things that did not help: tuning each model with 120
Optuna trials, adding CatBoost/SVR/MLP, an eight-model zoo, different loss
functions, dropping features, giving big projects extra weight, and stacking the
models with a second-level model. They are all recorded in
`experiments/report.md`.

## The honest warning

The local score is about 0.65, but the live score was about 0.75. That gap is too
big to be luck. The likely cause is a difference between our validation rows and
the hidden 500: the hidden set probably has more very large projects and more
categories that the training data barely covers. If we hold out whole categories
locally, the score drops to about 0.69, which supports that explanation.

No change in this folder fixes that. Expect a score near 0.75 again unless the
hidden sample happens to be easier than the training data.

## How to run it

```bash
pip install -r requirements.txt

python train.py     # about 80 seconds; writes model_bundle.joblib (~38 MB)
python predict.py   # reads test.csv; writes predictions.csv
```

`predict.py` loads the saved bundle. If the bundle is missing or from an
incompatible version, it retrains from `train.csv` first. Both paths were tested
in a clean folder.

## What is in the folder

- `train.py` — fits the final model on all of `train.csv`.
- `predict.py` — loads the saved model and writes `predictions.csv`.
- `pipeline_utils.py` — all the feature work, the four models, bagging, and the
  prediction path.
- `requirements.txt` — pinned package versions.
- `model_bundle.joblib` — the already-trained model.
- `experiments/report.md` — the full story of what was tried and rejected.

`project_id` is only copied to the output. `hours_spent`, `log_hours` and
`hours_bucket` are never used as inputs.
