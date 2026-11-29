"""Merge cached zoo OOF files (same folds) into one tag, dropping duplicates.

Example:
  python experiments/merge_caches.py --out full_mix --parts full,full_default \
      --keep ExtraTrees,KernelRidge --prefer full_default
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

CACHE = C.EXPERIMENTS / "cache"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--prefer", default="", help="part whose duplicate model wins")
    ap.add_argument("--drop", default="")
    args = ap.parse_args()

    parts = args.parts.split(",")
    drop = set(x for x in args.drop.split(",") if x)
    prefer = args.prefer

    for seed in C.CV_SEEDS:
        cols, names, y, ly = [], [], None, None
        chosen: dict[str, int] = {}
        for part in parts:
            z = np.load(CACHE / f"zoo_{part}_seed{seed}.npz", allow_pickle=True)
            if y is None:
                y, ly = z["y"], z["log_y"]
            for j, name in enumerate(z["model_names"]):
                name = str(name)
                if name in drop:
                    continue
                if name in chosen:
                    if part != prefer:
                        continue
                    cols[chosen[name]] = z["oof_log"][:, j]
                    continue
                chosen[name] = len(names)
                names.append(name)
                cols.append(z["oof_log"][:, j])
        oof = np.column_stack(cols)
        path = CACHE / f"zoo_{args.out}_seed{seed}.npz"
        np.savez_compressed(
            path, oof_log=oof, model_names=np.array(names), y=y, log_y=ly
        )
        print(f"seed {seed}: {len(names)} models -> {path.name} {names}")


if __name__ == "__main__":
    main()
