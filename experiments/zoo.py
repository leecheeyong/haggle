"""Run the model zoo over the fixed 10-fold CV and cache out-of-fold preds.

Usage:
  python experiments/zoo.py --models ExtraTrees,RandomForest,KNN \
      --tag zoo_screen --seeds 11

OOF predictions are saved to experiments/cache/zoo_<tag>_seed<seed>.npz and
can be combined later with experiments/stack_search.py. Nothing is fitted on
the holdout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import zoo_models as Z

PIPE = Path(__file__).resolve().parent / "final_pipeline_utils.py"
CACHE = C.EXPERIMENTS / "cache"


def load_params(path: str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def run(seed: int, models: list[str], params: dict, imp_threshold: float, n_jobs: int):
    df = C.load_train()
    splits = C.build_splits(df)
    mod = C.load_module(PIPE, f"zoo_pipe_{seed}")
    train_idx = splits.train_idx
    train_df = df.iloc[train_idx].reset_index(drop=True)
    cols = C.raw_feature_cols(train_df, mod)
    train_df = train_df[cols].copy()
    y = df["hours_spent"].values[train_idx]
    log_y = np.log1p(y)

    oof = np.zeros((len(train_df), len(models)))
    t0 = time.time()
    for fold, (tr_rel, va_rel) in enumerate(splits.folds[seed]):
        tr_df = train_df.iloc[tr_rel].reset_index(drop=True)
        va_df = train_df.iloc[va_rel].reset_index(drop=True)
        pipe = mod.DualViewPipeline(imp_threshold=imp_threshold)
        views_tr = pipe.fit_transform(tr_df, log_y[tr_rel], seed=42 + fold)
        views_va = pipe.transform(va_df)
        for j, name in enumerate(models):
            m = Z.build(name, params.get(name), seed=42 + fold, n_jobs=n_jobs)
            Z.fit_model(name, m, views_tr, log_y[tr_rel])
            oof[va_rel, j] = Z.predict_model(name, m, views_va)
        print(
            f"    seed {seed} fold {fold + 1}/{len(splits.folds[seed])} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    runtime = time.time() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"zoo_{TAG}_seed{seed}.npz"
    np.savez_compressed(
        path, oof_log=oof, model_names=np.array(models), y=y, log_y=log_y
    )
    scores = {
        name: C.rmsle(
            y,
            np.clip(np.expm1(np.clip(oof[:, j], log_y.min(), log_y.max())), 0, 140.7),
        )
        for j, name in enumerate(models)
    }
    print(f"  saved {path.name} in {runtime:.0f}s")
    for name, s in scores.items():
        print(f"    {name:<14} {s:.5f}")
    return oof, scores, runtime


def main() -> None:
    global TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", default="11,22,33")
    ap.add_argument("--params-file", default=str(C.EXPERIMENTS / "zoo_params.json"))
    ap.add_argument("--imp-threshold", type=float, default=0.0008)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    TAG = args.tag
    seeds = [int(s) for s in args.seeds.split(",")]
    models = list(Z.DEFAULTS) if args.models == "all" else args.models.split(",")
    params = load_params(args.params_file)

    all_scores = []
    runtime = 0.0
    for seed in seeds:
        print(f"=== {TAG} seed {seed} ===", flush=True)
        _, scores, rt = run(seed, models, params, args.imp_threshold, args.n_jobs)
        all_scores.append(scores)
        runtime += rt

    means = {
        name: float(np.mean([s[name] for s in all_scores])) for name in models
    }
    print(f"\n{TAG} mean per-model:")
    for name in sorted(means, key=means.get):
        print(f"    {name:<14} {means[name]:.5f}")

    if len(seeds) == 3 and not args.no_log:
        C.append_experiment(
            dict(
                exp_id=TAG,
                tag=TAG,
                change=f"model zoo CV: {', '.join(models)}",
                cv_seed="11,22,33",
                mean_blend_rmsle="",
                seed_11="", seed_22="", seed_33="",
                delta_vs_baseline="",
                runtime_s=round(runtime, 1),
                model_size_mb="",
                accepted="zoo",
                notes=json.dumps({k: round(v, 5) for k, v in means.items()}),
            )
        )


if __name__ == "__main__":
    main()
