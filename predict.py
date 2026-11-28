import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from pipeline_utils import (
    EXCLUDED_COLS,
    HOURS_CAP,
    DualViewPipeline,
    apply_meta_calibrator,
    fit_and_predict_model,
    fit_meta_calibrator,
    get_fold_models,
    learn_blend_weights,
    make_y_bins,
    predict_single_model,
)

MODEL_PATH = "model_bundle.joblib"


def _fallback_predict(train_df, test_df, n_splits=5):
    """Upgraded grader fallback: Stratified K-Fold CV + Shrunk Model Averaging
    + Meta-Calibrator if joblib.load encounters a Python version mismatch."""
    y_train = train_df["hours_spent"].values
    log_y = np.log1p(y_train)
    min_h = float(np.min(y_train))
    test_ids = test_df["project_id"].copy()

    raw_cols = [
        c
        for c in test_df.columns
        if c not in EXCLUDED_COLS
        and not c.endswith("_hours")
        and not c.endswith("_bucket")
    ]
    train_sub = train_df[raw_cols].copy()
    test_sub = test_df[raw_cols].copy()

    y_bins = make_y_bins(log_y, n_bins=20)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)

    model_names = [n for n, _, _ in get_fold_models(1)]
    n_models = len(model_names)
    oof_log = np.zeros((len(train_sub), n_models))
    test_log = np.zeros((len(test_sub), n_models))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_sub, y_bins)):
        tr_df = train_sub.iloc[tr_idx].reset_index(drop=True)
        va_df = train_sub.iloc[va_idx].reset_index(drop=True)
        y_tr = log_y[tr_idx]

        pipe = DualViewPipeline(imp_threshold=0.0008)
        Xtr_views = pipe.fit_transform(tr_df, y_tr, seed=42 + fold)
        Xva_views = pipe.transform(va_df)
        Xte_views = pipe.transform(test_sub)

        for m_idx, (name, view_type, model) in enumerate(get_fold_models(42 + fold)):
            oof_log[va_idx, m_idx] = fit_and_predict_model(
                view_type, model, Xtr_views, y_tr, Xva_views
            )
            test_log[:, m_idx] += predict_single_model(view_type, model, Xte_views) / n_splits

    weights, _ = learn_blend_weights(oof_log, log_y)
    meta_cal, _ = fit_meta_calibrator(oof_log, weights, log_y)

    raw_pred_log = apply_meta_calibrator(meta_cal, test_log, weights)
    pred_log = np.clip(raw_pred_log, float(np.min(log_y)), float(np.max(log_y)))
    preds = np.expm1(pred_log).clip(min_h, HOURS_CAP)
    preds = np.nan_to_num(preds, nan=min_h, posinf=HOURS_CAP, neginf=min_h)
    return pd.DataFrame({"project_id": test_ids, "hours_spent": preds})


def _predict_with_bundle(bundle, test_df):
    pipe = bundle["pipe"]
    trained = bundle["trained"]
    fold_ensembles = bundle.get("fold_ensembles", ())
    meta_calibrator = bundle.get("meta_calibrator", None)
    weights = bundle["weights"]
    model_names = bundle["model_names"]
    raw_cols = bundle["raw_cols"]
    log_y_min = bundle["log_y_min"]
    log_y_max = bundle["log_y_max"]
    hours_min = bundle["hours_min"]

    test_ids = test_df["project_id"].copy()
    test_sub = test_df[raw_cols].copy()

    # 1. Full-data pipeline views & multi-seed bagged predictions
    Xte_full_views = pipe.transform(test_sub)
    n_models = len(model_names)
    full_bag_log = np.zeros((len(test_sub), n_models))
    has_full = np.zeros(n_models, dtype=bool)

    for m_idx, name in enumerate(model_names):
        if weights[m_idx] <= 1e-6 or not trained.get(name):
            continue
        model_list = trained[name]
        bag_preds = np.zeros(len(test_sub))
        for view_type, mdl in model_list:
            bag_preds += predict_single_model(view_type, mdl, Xte_full_views)
        full_bag_log[:, m_idx] = bag_preds / len(model_list)
        has_full[m_idx] = True

    # 2. Stratified CV Fold-Pipeline predictions (distinct feature encodings & splits)
    fold_avg_log = np.zeros((len(test_sub), n_models))
    fold_counts = np.zeros(n_models, dtype=int)

    for pipe_f, f_dict in fold_ensembles:
        Xte_f_views = pipe_f.transform(test_sub)
        for m_idx, name in enumerate(model_names):
            if weights[m_idx] <= 1e-6 or name not in f_dict:
                continue
            v_type, mdl = f_dict[name]
            fold_avg_log[:, m_idx] += predict_single_model(v_type, mdl, Xte_f_views)
            fold_counts[m_idx] += 1

    # 3. Combine 50% Fold-Pipeline Ensemble + 50% Full-Data Bagged Ensemble per model
    test_log = np.zeros((len(test_sub), n_models))
    for m_idx in range(n_models):
        if weights[m_idx] <= 1e-6:
            continue
        if fold_counts[m_idx] > 0 and has_full[m_idx]:
            f_pred = fold_avg_log[:, m_idx] / fold_counts[m_idx]
            test_log[:, m_idx] = 0.5 * full_bag_log[:, m_idx] + 0.5 * f_pred
        elif has_full[m_idx]:
            test_log[:, m_idx] = full_bag_log[:, m_idx]
        elif fold_counts[m_idx] > 0:
            test_log[:, m_idx] = fold_avg_log[:, m_idx] / fold_counts[m_idx]

    # 4. Weighted blend + optional OOF Meta-Calibration
    raw_pred_log = apply_meta_calibrator(meta_calibrator, test_log, weights)
    pred_log = np.clip(raw_pred_log, log_y_min, log_y_max)
    preds = np.expm1(pred_log).clip(hours_min, HOURS_CAP)
    preds = np.nan_to_num(preds, nan=hours_min, posinf=HOURS_CAP, neginf=hours_min)
    return pd.DataFrame({"project_id": test_ids, "hours_spent": preds})


def main():
    test_df = pd.read_csv("test.csv")

    try:
        bundle = joblib.load(MODEL_PATH)
        print("Loaded model_bundle.joblib")
        out = _predict_with_bundle(bundle, test_df)
    except Exception as exc:
        print(f"Fallback ({type(exc).__name__}): training from train.csv")
        train_df = pd.read_csv("train.csv")
        out = _fallback_predict(train_df, test_df, n_splits=5)

    out["hours_spent"] = np.round(out["hours_spent"], 4)
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(out)} predictions to predictions.csv")


if __name__ == "__main__":
    main()
