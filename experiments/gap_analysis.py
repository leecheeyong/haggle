"""Gap investigation: duplicates, leakage, error slices, feature consistency."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def feature_frame(df):
    cols = [
        c
        for c in df.columns
        if c not in ("project_id", "hours_spent", "log_hours", "hours_bucket")
    ]
    return df[cols].copy()


def main():
    df = C.load_train()
    splits = C.build_splits(df)
    y = df["hours_spent"].values
    log_y = np.log1p(y)
    X = feature_frame(df)

    print("=== Basic shape / split ===")
    print(df.shape, splits.meta)
    print("hours quantiles:", np.round(np.quantile(y, [0, .01, .1, .5, .9, .99, 1]), 3))

    # Exact duplicate feature rows
    dup_key = X.fillna("__nan__").astype(str).agg("|".join, axis=1)
    groups = dup_key.groupby(dup_key).indices
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}
    dup_rows = sum(len(v) for v in dup_groups.values())
    print("\n=== Exact duplicate feature rows (all raw feature columns) ===")
    print("duplicate groups:", len(dup_groups), "rows involved:", dup_rows)
    if dup_groups:
        sizes = pd.Series([len(v) for v in dup_groups.values()])
        print("group size counts:", sizes.value_counts().sort_index().to_dict())
        spread = []
        for v in list(dup_groups.values())[:100000]:
            if len(v) > 1:
                spread.append(float(np.ptp(log_y[v])))
        if spread:
            print(
                "log-hours spread within duplicate groups: "
                f"median={np.median(spread):.3f}, p90={np.quantile(spread,.9):.3f}, max={max(spread):.3f}"
            )

    # Near duplicates on standardized numeric features
    num = X.apply(pd.to_numeric, errors="coerce")
    num = num.fillna(num.median(numeric_only=True)).fillna(0)
    sd = num.std().replace(0, 1)
    Z = ((num - num.mean()) / sd).to_numpy()
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=2).fit(Z)
    dist, ind = nn.kneighbors(Z)
    nn_dist = dist[:, 1]
    nn_idx = ind[:, 1]
    nn_dlog = np.abs(log_y - log_y[nn_idx])
    print("\n=== Nearest-neighbour structure (standardized raw features) ===")
    for q in [0.001, 0.01, 0.05, 0.1, 0.5]:
        print(f"  nn distance p{q*100:g}: {np.quantile(nn_dist, q):.4f}")
    for thr in [1e-6, 1e-3, 1e-2, 5e-2, 1e-1]:
        m = nn_dist <= thr
        print(
            f"  nn_dist<={thr:g}: n={int(m.sum())}, "
            f"median |dlogy|={np.median(nn_dlog[m]) if m.any() else float('nan'):.3f}"
        )

    # Cross-fold exact duplicates and baseline errors
    cache = C.EXPERIMENTS / "cache" / "baseline_ff450fc_seed11.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        oof_log = z["oof_log"]
        # use cross-fitted weights via baseline module for an honest row-level prediction
        mod = C.load_module("/tmp/opencode/ff450fc/pipeline_utils.py", "baseline_pipeline")
        ev = C.evaluate_oof(
            oof_log,
            z["y"],
            z["log_y"],
            splits.folds[11],
            mod.learn_blend_weights,
            HOURS_CAP=mod.HOURS_CAP,
        )
        row_sq = (np.log1p(z["y"]) - np.log1p(ev["blend_pred"])) ** 2
        print("\n=== Exact duplicate rows across CV folds (seed 11) ===")
        n_cross = 0
        cross_rows = []
        for tr_rel, va_rel in splits.folds[11]:
            tr_keys = set(dup_key.iloc[splits.train_idx[tr_rel]])
            for rel in va_rel:
                if dup_key.iloc[splits.train_idx[rel]] in tr_keys:
                    n_cross += 1
                    cross_rows.append(rel)
        print("validation rows with an exact duplicate in their training fold:", n_cross)
        cross_rows = np.array(cross_rows, dtype=int)
        if len(cross_rows):
            mask = np.zeros(len(z["y"]), dtype=bool)
            mask[cross_rows] = True
            print(
                f"  RMSLE on those rows={np.sqrt(row_sq[mask].mean()):.5f}, "
                f"other rows={np.sqrt(row_sq[~mask].mean()):.5f}"
            )
            # same-fold group check: use all rows with any exact duplicate
            any_dup = np.array([len(dup_groups.get(k, [])) > 1 for k in dup_key.iloc[splits.train_idx]])
            if any_dup.any():
                print(
                    f"  RMSLE on rows with any exact duplicate={np.sqrt(row_sq[any_dup].mean()):.5f}, "
                    f"others={np.sqrt(row_sq[~any_dup].mean()):.5f}"
                )

        # Error slices by hours range, missing cells, category groups
        print("\n=== Baseline error slices (seed 11, cross-fitted blend) ===")
        train_df = df.iloc[splits.train_idx].reset_index(drop=True)
        tmp = pd.DataFrame(
            {
                "y": z["y"],
                "sq": row_sq,
                "hours_bucket": train_df["hours_bucket"].astype(str),
                "missing": train_df[
                    [c for c in train_df.columns if c not in ("project_id", "hours_spent", "log_hours", "hours_bucket")]
                ].isna().sum(axis=1),
                "project_category": train_df["project_category"].astype(str),
                "hosting_type": train_df["hosting_type"].astype(str),
                "primary_language": train_df["primary_language"].astype(str),
            }
        )
        for col in ["hours_bucket", "project_category", "hosting_type", "primary_language"]:
            g = tmp.groupby(col).agg(n=("sq", "size"), rmsle=("sq", lambda s: np.sqrt(s.mean())))
            g = g.sort_values("n", ascending=False)
            print(f"\n-- by {col} --")
            print(g.head(20).to_string())
        tmp["missing_bin"] = pd.cut(tmp["missing"], [-1, 0, 2, 5, 10, 100], labels=["0", "1-2", "3-5", "6-10", ">10"])
        g = tmp.groupby("missing_bin", observed=True).agg(n=("sq", "size"), rmsle=("sq", lambda s: np.sqrt(s.mean())))
        print("\n-- by missing-cell count --")
        print(g.to_string())


if __name__ == "__main__":
    main()
