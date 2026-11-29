"""Run a pipeline module on the fixed evaluation splits and log the result."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def equal_weights(oof_log, y_log):
    n = oof_log.shape[1]
    w = np.full(n, 1.0 / n)
    return w, C.rmsle(np.expm1(oof_log @ w), np.expm1(y_log))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--change", default="")
    ap.add_argument("--seeds", default="11,22,33")
    ap.add_argument("--blend", default="module", choices=["module", "equal"])
    ap.add_argument("--models", default=None, help="comma-separated model names")
    ap.add_argument("--seed-base", type=int, default=42)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s]
    model_filter = set(args.models.split(",")) if args.models else None
    df = C.load_train()
    splits = C.build_splits(df)
    mod = C.load_module(args.module, f"variant_{args.tag.replace('-', '_')}")
    learn_fn = mod.learn_blend_weights if args.blend == "module" else equal_weights

    cache_dir = C.EXPERIMENTS / "cache"
    cache_dir.mkdir(exist_ok=True)
    rows = []
    for seed in seeds:
        print(f"=== {args.tag} CV seed {seed} ===", flush=True)
        res = C.run_cv(
            mod, df, splits, seed, seed_base=args.seed_base, model_filter=model_filter
        )
        ev = C.evaluate_oof(
            res["oof_log"], res["y"], res["log_y"], splits.folds[seed], learn_fn,
            HOURS_CAP=mod.HOURS_CAP,
        )
        print(f"  cross-fitted blend RMSLE: {ev['blend_rmsle']:.5f}", flush=True)
        for i, name in enumerate(res["model_names"]):
            print(f"    {name:<16} {ev['per_model'][i]:.5f}", flush=True)
        print(f"  runtime: {res['runtime_s']:.1f}s", flush=True)
        np.savez_compressed(
            cache_dir / f"{args.tag}_seed{seed}.npz",
            oof_log=res["oof_log"], y=res["y"], log_y=res["log_y"],
            model_names=np.array(res["model_names"]), weights=ev["weights"],
        )
        rows.append(
            dict(
                seed=seed,
                score=ev["blend_rmsle"],
                runtime=res["runtime_s"],
                per_model="; ".join(
                    f"{n}={ev['per_model'][i]:.5f}"
                    for i, n in enumerate(res["model_names"])
                ),
            )
        )

    scores = [r["score"] for r in rows]
    mean = float(np.mean(scores)) if scores else float("nan")
    if len(rows) == 3:
        C.append_experiment(
            dict(
                exp_id=args.tag,
                tag=args.tag,
                change=args.change,
                cv_seed="11,22,33",
                mean_blend_rmsle=mean,
                seed_11=rows[0]["score"],
                seed_22=rows[1]["score"],
                seed_33=rows[2]["score"],
                delta_vs_baseline=mean - 0.653203,
                runtime_s=sum(r["runtime"] for r in rows),
                model_size_mb="",
                accepted="",
                notes=args.notes,
            )
        )
    print(f"\n{args.tag} mean: {mean:.5f}")
    for r in rows:
        print(f"  seed {r['seed']}: {r['score']:.5f} ({r['runtime']:.1f}s)")


if __name__ == "__main__":
    main()
