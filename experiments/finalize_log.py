"""Finalize experiments.csv: add missing runs, set accept/reject flags, order rows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

CSV = C.EXPERIMENTS / "experiments.csv"
COLS = [
    "exp_id", "tag", "change", "cv_seed", "mean_blend_rmsle",
    "seed_11", "seed_22", "seed_33", "delta_vs_baseline",
    "runtime_s", "model_size_mb", "accepted", "notes",
]

NEW_ROWS = [
    dict(
        exp_id="baseline_ff450fc", tag="baseline_ff450fc",
        change="ff450fc baseline re-run on fixed 85% / 10-fold CV",
        cv_seed="11,22,33", mean_blend_rmsle=0.653203,
        seed_11=0.655100, seed_22=0.650980, seed_33=0.653530,
        delta_vs_baseline=0.0, runtime_s=1481.7, model_size_mb=27.9,
        accepted="baseline",
        notes="cross-fitted convex blend weights; 15% holdout untouched",
    ),
    dict(
        exp_id="eq4_lgbm_xgb", tag="eq4_lgbm_xgb",
        change="add LightGBM + XGBoost to the 4-model ensemble, convex blend",
        cv_seed="11", mean_blend_rmsle=0.654340,
        seed_11=0.654340, seed_22=None, seed_33=None,
        delta_vs_baseline=0.001137, runtime_s=1701.0, model_size_mb=None,
        accepted="no",
        notes="seed 11 screen; worse than eq4 convex (0.65435) and eq4 equal (0.65350); remaining seeds stopped",
    ),
    dict(
        exp_id="eq4_catboost_screen", tag="eq4_catboost_screen",
        change="add CatBoost to the 4-model ensemble, convex blend",
        cv_seed="11", mean_blend_rmsle=0.654350,
        seed_11=0.654350, seed_22=None, seed_33=None,
        delta_vs_baseline=0.001147, runtime_s=519.3, model_size_mb=None,
        accepted="no",
        notes="seed 11 screen; no gain over eq4",
    ),
    dict(
        exp_id="tuning_lgbm", tag="tuning",
        change="6-point random search, inner 3-fold CV inside outer training fold",
        cv_seed="inner3", mean_blend_rmsle=None,
        seed_11=None, seed_22=None, seed_33=None,
        delta_vs_baseline=None, runtime_s=None, model_size_mb=None,
        accepted="diagnostic",
        notes="best inner rmse_log 0.66902; tuned LGBM still not better than eq4 members; no outer-CV gain",
    ),
    dict(
        exp_id="tuning_xgb", tag="tuning",
        change="6-point random search, inner 3-fold CV inside outer training fold",
        cv_seed="inner3", mean_blend_rmsle=None,
        seed_11=None, seed_22=None, seed_33=None,
        delta_vs_baseline=None, runtime_s=None, model_size_mb=None,
        accepted="diagnostic",
        notes="default params won (0.66585); tuned settings no better",
    ),
    dict(
        exp_id="tuning_catboost", tag="tuning",
        change="6-point random search, inner 3-fold CV inside outer training fold",
        cv_seed="inner3", mean_blend_rmsle=None,
        seed_11=None, seed_22=None, seed_33=None,
        delta_vs_baseline=None, runtime_s=None, model_size_mb=None,
        accepted="diagnostic",
        notes="default params won (0.66233); tuned settings no better",
    ),
    dict(
        exp_id="holdout_baseline_ff450fc", tag="holdout",
        change="one-shot 15% holdout, ff450fc with CV-learned blend weights",
        cv_seed="holdout", mean_blend_rmsle=0.676450,
        seed_11=0.676450, seed_22=None, seed_33=None,
        delta_vs_baseline=0.0, runtime_s=None, model_size_mb=27.9,
        accepted="holdout",
        notes="675 rows; bootstrap 95% CI [0.63475, 0.71730]",
    ),
    dict(
        exp_id="holdout_final_eq4", tag="holdout",
        change="one-shot 15% holdout, final 4-model equal-weight candidate",
        cv_seed="holdout", mean_blend_rmsle=0.677090,
        seed_11=0.677090, seed_22=None, seed_33=None,
        delta_vs_baseline=0.000640, runtime_s=None, model_size_mb=26.5,
        accepted="recommended",
        notes="675 rows; paired diff +0.00064, 95% CI [-0.00259, 0.00386], P(better)=0.353",
    ),
]

FLAGS = {
    "eq4_compare": ("yes", "beats baseline on all 3 seeds; mean delta -0.00123"),
    "eq4_unseenfix": ("included (robustness)", "CV unchanged; unseen categories map to fitted 'missing'"),
    "eq4_seedbag2": ("no", "0.65182 vs 0.65198: gain 0.00016, below 0.001 bar; keep simpler model"),
    "eq4_loss_mae_q80": ("no", "0.65252 vs 0.65198; MAE/quantile members did not help"),
    "eq4_drop_unstable": ("no", "0.65581, clearly worse; unstable-feature removal rejected"),
    "eq4_lgbm_xgb": ("no", "seed 11 0.65434 vs 0.65350; no gain, much slower"),
    "eq4_catboost_screen": ("no", "seed 11 0.65435 vs 0.65350; no gain"),
    "eq4_duplicate_grouped_cv": ("diagnostic", "0.65378 vs 0.65350 random: duplicate leakage negligible"),
    "blend_eq4_compare": ("no (not >0.001 better)", "ridge 0.65185 vs equal 0.65198; equal kept for simplicity"),
    "blend_baseline_ff450fc": ("no (not >0.001 better)", "ridge 0.65242 vs convex 0.65320; gain 0.0008 below bar"),
}

ORDER = [
    "baseline_ff450fc",
    "eq4_compare",
    "eq4_unseenfix",
    "eq4_seedbag2",
    "eq4_drop_unstable",
    "eq4_loss_mae_q80",
    "eq4_lgbm_xgb",
    "eq4_catboost_screen",
    "tuning_lgbm",
    "tuning_xgb",
    "tuning_catboost",
    "eq4_duplicate_grouped_cv",
    "blend_baseline_ff450fc",
    "blend_eq4_compare",
    "stress_baseline_ff450fc_project_category",
    "stress_baseline_ff450fc_hosting_type",
    "stress_baseline_ff450fc_primary_language",
    "stress_eq4_unseenfix_project_category",
    "stress_eq4_unseenfix_hosting_type",
    "stress_eq4_unseenfix_primary_language",
    "stress_eq4_drop_unstable_project_category",
    "stress_eq4_drop_unstable_hosting_type",
    "stress_eq4_drop_unstable_primary_language",
    "holdout_baseline_ff450fc",
    "holdout_final_eq4",
]


def main() -> None:
    rows = pd.read_csv(CSV).to_dict("records") if CSV.exists() else []
    by_id = {r["exp_id"]: r for r in rows}
    for r in NEW_ROWS:
        by_id[r["exp_id"]] = {**by_id.get(r["exp_id"], {}), **r}
    for key, (flag, note) in FLAGS.items():
        if key in by_id:
            by_id[key]["accepted"] = flag
            if note:
                by_id[key]["notes"] = note
    ordered = [by_id[k] for k in ORDER if k in by_id]
    ordered += [r for k, r in by_id.items() if k not in ORDER]
    df = pd.DataFrame(ordered)
    for c in COLS:
        if c not in df:
            df[c] = None
    df = df[COLS]
    df.to_csv(CSV, index=False)

    (C.EXPERIMENTS / "package_versions.json").write_text(
        json.dumps(C.package_versions(), indent=2) + "\n"
    )
    print(df[["exp_id", "mean_blend_rmsle", "accepted"]].to_string(index=False))
    print(f"\n{len(df)} rows -> {CSV}")


if __name__ == "__main__":
    main()
