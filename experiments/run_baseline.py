"""Re-run the ff450fc setup on the fixed evaluation splits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

BASELINE_MODULE = Path("/tmp/opencode/ff450fc/pipeline_utils.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="single CV seed")
    ap.add_argument("--tag", default="baseline_ff450fc")
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    mod = C.load_module(BASELINE_MODULE, "baseline_pipeline")
    seeds = [args.seed] if args.seed else list(C.CV_SEEDS)

    cache_dir = C.EXPERIMENTS / "cache"
    cache_dir.mkdir(exist_ok=True)
    rows = []
    for seed in seeds:
        print(f"=== {args.tag} CV seed {seed} ===", flush=True)
        res = C.run_cv(mod, df, splits, seed)
        ev = C.evaluate_oof(
            res["oof_log"],
            res["y"],
            res["log_y"],
            splits.folds[seed],
            mod.learn_blend_weights,
            HOURS_CAP=mod.HOURS_CAP,
        )
        # in-sample reference (matches the old README style)
        w_full, _ = mod.learn_blend_weights(res["oof_log"], res["log_y"])
        full_log = np.clip(
            res["oof_log"] @ w_full, res["log_y"].min(), res["log_y"].max()
        )
        full_pred = np.clip(np.expm1(full_log), 0.0, mod.HOURS_CAP)
        full_score = C.rmsle(res["y"], full_pred)

        print(f"  cross-fitted blend RMSLE: {ev['blend_rmsle']:.5f}")
        print(f"  in-sample-weight RMSLE:  {full_score:.5f}")
        for i, name in enumerate(res["model_names"]):
            print(f"    {name:<16} {ev['per_model'][i]:.5f}")
        print(f"  runtime: {res['runtime_s']:.1f}s", flush=True)

        np.savez_compressed(
            cache_dir / f"{args.tag}_seed{seed}.npz",
            oof_log=res["oof_log"],
            y=res["y"],
            log_y=res["log_y"],
            model_names=np.array(res["model_names"]),
            fold_tr=np.array([f[0] for f in splits.folds[seed]], dtype=object),
            fold_va=np.array([f[1] for f in splits.folds[seed]], dtype=object),
            weights=ev["weights"],
        )
        rows.append(
            dict(
                tag=args.tag,
                cv_seed=seed,
                mean_blend_rmsle=ev["blend_rmsle"],
                in_sample_weight_rmsle=full_score,
                runtime_s=res["runtime_s"],
                per_model="; ".join(
                    f"{n}={ev['per_model'][i]:.5f}"
                    for i, n in enumerate(res["model_names"])
                ),
            )
        )

    if len(rows) > 1:
        mean = float(np.mean([r["mean_blend_rmsle"] for r in rows]))
        print(f"\n{args.tag} mean cross-fitted blend RMSLE: {mean:.5f}")
        for r in rows:
            print(f"  seed {r['cv_seed']}: {r['mean_blend_rmsle']:.5f}")
        C.append_experiment(
            dict(
                exp_id=f"{args.tag}_all",
                tag=args.tag,
                change="ff450fc baseline re-run",
                cv_seed="11,22,33",
                mean_blend_rmsle=mean,
                seed_11=rows[0]["mean_blend_rmsle"],
                seed_22=rows[1]["mean_blend_rmsle"],
                seed_33=rows[2]["mean_blend_rmsle"],
                delta_vs_baseline=0.0,
                runtime_s=sum(r["runtime_s"] for r in rows),
                model_size_mb="",
                accepted="baseline",
                notes="cross-fitted blend weights; fixed 15% holdout untouched",
            )
        )


if __name__ == "__main__":
    main()
