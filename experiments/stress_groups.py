"""Hold out whole groups (category/hosting/language) to probe distribution shift."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["project_category", "hosting_type", "primary_language"])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--module", default="/tmp/opencode/ff450fc/pipeline_utils.py")
    ap.add_argument("--tag", default="baseline_ff450fc")
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    mod = C.load_module(args.module, f"stress_{args.group}")
    train_idx = splits.train_idx
    train_sub = df.iloc[train_idx].reset_index(drop=True)
    cols = C.raw_feature_cols(train_sub, mod)
    train_sub = train_sub[cols].copy()
    y = df["hours_spent"].values[train_idx]
    log_y = np.log1p(y)
    groups = df.iloc[train_idx][args.group].fillna("missing").astype(str).values

    gkf = GroupKFold(n_splits=args.n_splits)
    folds = [(tr.astype(int), va.astype(int)) for tr, va in gkf.split(train_sub, groups=groups)]
    print(f"=== {args.tag} GroupKFold {args.group} ({args.n_splits} folds) ===", flush=True)
    print("held-out group sizes:", [len(set(groups[va])) for _, va in folds], flush=True)

    res = C.run_cv(mod, df, C.Splits(splits.holdout_idx, train_idx, {1: folds}, splits.bins), 1)
    ev = C.evaluate_oof(
        res["oof_log"], res["y"], res["log_y"], folds, mod.learn_blend_weights,
        HOURS_CAP=mod.HOURS_CAP,
    )
    print(f"GroupKFold {args.group} cross-fitted blend RMSLE: {ev['blend_rmsle']:.5f}")
    for i, name in enumerate(res["model_names"]):
        print(f"  {name:<16} {ev['per_model'][i]:.5f}")

    row_sq = (res["log_y"] - ev["blend_log"]) ** 2
    tmp = pd.DataFrame({"group": groups, "sq": row_sq})
    g = tmp.groupby("group").agg(n=("sq", "size"), rmsle=("sq", lambda s: np.sqrt(s.mean())))
    print(g.sort_values("n", ascending=False).head(20).to_string())

    cache_dir = C.EXPERIMENTS / "cache"
    cache_dir.mkdir(exist_ok=True)
    np.savez_compressed(
        cache_dir / f"{args.tag}_group_{args.group}.npz",
        oof_log=res["oof_log"], y=res["y"], log_y=res["log_y"],
        model_names=np.array(res["model_names"]), weights=ev["weights"],
        groups=groups,
    )
    C.append_experiment(
        dict(
            exp_id=f"stress_{args.tag}_{args.group}",
            tag=args.tag,
            change=f"GroupKFold hold out {args.group}",
            cv_seed="group5",
            mean_blend_rmsle=ev["blend_rmsle"],
            seed_11=ev["blend_rmsle"], seed_22="", seed_33="",
            delta_vs_baseline="",
            runtime_s=res["runtime_s"],
            model_size_mb="",
            accepted="stress",
            notes="whole groups held out; cross-fitted blend",
        )
    )


if __name__ == "__main__":
    main()
