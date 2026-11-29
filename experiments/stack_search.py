"""Search blends/stacks over cached OOF predictions (no retraining).

All weights are cross-fitted: for each validation fold the weights are learned
only on the other folds' OOF rows. The 15% holdout is never touched.

Usage:
  python experiments/stack_search.py --tag zoo_full
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from blend_compare import cross_fit_linear, score

CACHE = C.EXPERIMENTS / "cache"


def load_zoo(tag: str, seed: int):
    z = np.load(CACHE / f"zoo_{tag}_seed{seed}.npz", allow_pickle=True)
    return z["oof_log"], list(z["model_names"]), z["y"], z["log_y"]


def load_eq4(seed: int):
    z = np.load(CACHE / f"eq4_unseenfix_seed{seed}.npz", allow_pickle=True)
    return z["oof_log"], list(z["model_names"]), z["y"], z["log_y"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--methods", default="equal,greedy,convex,nnridge,ridge")
    ap.add_argument("--max-subset", type=int, default=3)
    ap.add_argument("--subsets-file", default=None)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    df = C.load_train()
    splits = C.build_splits(df)
    methods = args.methods.split(",")

    # Baseline reference (the current recommended model).
    eq4_scores = {}
    for seed in C.CV_SEEDS:
        oof, _, y, ly = load_eq4(seed)
        pred, _ = cross_fit_linear(oof, ly, splits.folds[seed], "equal")
        eq4_scores[seed] = score(pred, y, ly)
    eq4_mean = float(np.mean(list(eq4_scores.values())))
    print(f"eq4 reference: {eq4_mean:.5f} {dict(eq4_scores)}")

    zoo = {}
    for seed in C.CV_SEEDS:
        zoo[seed] = load_zoo(args.tag, seed)
    names = zoo[C.CV_SEEDS[0]][1]
    print(f"zoo models: {names}")

    # Candidate subsets: core four, then core plus each extra, then all.
    core = [n for n in ["ExtraTrees", "HistGB_Native", "HistGB_Deep", "KernelRidge"] if n in names]
    extras = [n for n in names if n not in core]
    if args.subsets_file:
        raw = json.loads(Path(args.subsets_file).read_text())
        subsets = {k: [n for n in v if n in names] for k, v in raw.items()}
    else:
        subsets = {"core": core}
        for n in extras:
            subsets[f"core+{n}"] = core + [n]
        if len(extras) >= 2:
            subsets["core+all_extras"] = core + extras
            # small combinations of extras, up to max-subset
            for k in range(2, min(args.max_subset, len(extras)) + 1):
                for combo in itertools.combinations(extras, k):
                    subsets["core+" + "+".join(combo)] = core + list(combo)
        subsets["all"] = list(names)

    results = []
    for sub_name, subset in subsets.items():
        idx = [names.index(n) for n in subset]
        row = {"subset": sub_name, "models": subset, "scores": {}}
        for method in methods:
            scores = []
            weights = []
            for seed in C.CV_SEEDS:
                oof, _, y, ly = zoo[seed]
                pred, w = cross_fit_linear(oof[:, idx], ly, splits.folds[seed], method)
                scores.append(score(pred, y, ly))
                weights.append(np.asarray(w))
            row["scores"][method] = scores
            row[f"mean_{method}"] = float(np.mean(scores))
            row[f"weights_{method}"] = np.mean(weights, axis=0).round(4).tolist()
        results.append(row)

    print("\nsubset" + " " * 32 + "".join(f"{m:>10}" for m in methods) + "   best")
    for r in sorted(results, key=lambda r: min(r[f"mean_{m}"] for m in methods)):
        best = min(methods, key=lambda m: r[f"mean_{m}"])
        print(
            f"{r['subset']:<38} "
            + "".join(f"{r['mean_' + m]:>10.5f}" for m in methods)
            + f"   {best} {r['mean_' + best]:.5f}  {np.round(r['scores'][best], 5)}"
        )

    best_row = min(results, key=lambda r: min(r[f"mean_{m}"] for m in methods))
    best_method = min(methods, key=lambda m: best_row[f"mean_{m}"])
    best_mean = best_row[f"mean_{best_method}"]
    print(f"\nBEST: {best_row['subset']} / {best_method} = {best_mean:.5f}")
    print(f"  weights: {best_row['weights_' + best_method]}")
    print(f"  models : {best_row['models']}")
    print(f"  delta vs eq4: {best_mean - eq4_mean:+.5f}")

    out = {
        "tag": args.tag,
        "eq4_reference": eq4_mean,
        "eq4_seeds": eq4_scores,
        "best": {
            "subset": best_row["subset"],
            "models": best_row["models"],
            "method": best_method,
            "mean": best_mean,
            "seeds": best_row["scores"][best_method],
            "weights": best_row["weights_" + best_method],
        },
        "results": [
            {
                "subset": r["subset"],
                "models": r["models"],
                **{f"mean_{m}": r[f"mean_{m}"] for m in methods},
                **{f"scores_{m}": r["scores"][m] for m in methods},
            }
            for r in results
        ],
    }
    path = C.EXPERIMENTS / f"stack_{args.tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved {path}")

    if not args.no_log:
        C.append_experiment(
            dict(
                exp_id=f"stack_{args.tag}",
                tag=args.tag,
                change=f"cross-fitted stack search ({best_row['subset']}, {best_method})",
                cv_seed="11,22,33",
                mean_blend_rmsle=round(best_mean, 6),
                seed_11=round(best_row["scores"][best_method][0], 6),
                seed_22=round(best_row["scores"][best_method][1], 6),
                seed_33=round(best_row["scores"][best_method][2], 6),
                delta_vs_baseline=round(best_mean - eq4_mean, 6),
                runtime_s=0,
                model_size_mb="",
                accepted="screen",
                notes=json.dumps(
                    {"models": best_row["models"], "method": best_method,
                     "weights": best_row["weights_" + best_method]}
                ),
            )
        )


if __name__ == "__main__":
    main()
