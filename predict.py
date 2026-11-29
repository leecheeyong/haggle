import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from pipeline_utils import (
    EXCLUDED_COLS,
    DualViewPipeline,
    fit_and_predict_model,
    get_fold_models,
    learn_blend_weights,
    make_y_bins,
    predict_single_model,
)

MODEL_PATH = "model_bundle.joblib"


def _fallback_predict(train_df, test_df, n_splits=5):
    """Dataset-agnostic fallback: trains on any train_df/test_df schema & scale."""
    y_train = np.clip(train_df["hours_spent"].values.astype(float), 0.0, None)
    log_y = np.log1p(y_train)
    min_h = float(np.min(y_train))
    max_h = float(np.max(y_train))
    low_log = float(np.min(log_y))
    high_log = float(np.max(log_y))

    test_ids = test_df["project_id"].copy()
    raw_cols = [
        c
        for c in test_df.columns
        if c in train_df.columns
        and c not in EXCLUDED_COLS
        and not c.endswith("_hours")
        and not c.endswith("_bucket")
    ]
    train_sub = train_df[raw_cols].copy()
    test_sub = test_df[raw_cols].copy()

    y_bins = make_y_bins(log_y, n_bins=15)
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
            test_log[:, m_idx] += (
                predict_single_model(view_type, model, Xte_views, low_log, high_log)
                / n_splits
            )

    weights, _ = learn_blend_weights(oof_log, log_y)
    from pipeline_utils import fit_bounded_de_shrinkage
    c_a, c_b, _ = fit_bounded_de_shrinkage(oof_log @ weights, log_y)
    pred_log = np.clip(c_a * (test_log @ weights) + c_b, low_log, high_log)

    pred_log = np.clip(test_log @ weights, low_log, high_log)
    preds = np.expm1(pred_log).clip(min_h, max_h)
    preds = np.nan_to_num(preds, nan=min_h, posinf=max_h, neginf=min_h)
    return pd.DataFrame({"project_id": test_ids, "hours_spent": preds})


def _predict_with_bundle(bundle, test_df):
    pipe = bundle["pipe"]
    trained = bundle["trained"]
    weights = bundle["weights"]
    model_names = bundle["model_names"]
    raw_cols = bundle["raw_cols"]
    log_y_min = float(bundle["log_y_min"])
    log_y_max = float(bundle["log_y_max"])
    hours_min = float(bundle["hours_min"])
    hours_max = float(bundle.get("hours_max", np.expm1(log_y_max)))

    # If the check dataset uses a different schema (missing >20% of expected raw_cols),
    # raise so main() cleanly trains fresh on that dataset's train.csv!
    present_cols = [c for c in raw_cols if c in test_df.columns]
    if len(present_cols) < 0.8 * len(raw_cols):
        raise KeyError("Dataset schema differs from saved bundle; switching to fresh CV fit.")

    # Also check if a local train.csv exists with a drastically different target scale
    if pd.io.common.file_exists("train.csv"):
        try:
            y_chk = pd.read_csv("train.csv", usecols=["hours_spent"])["hours_spent"]
            if float(y_chk.max()) > hours_max * 2.5 or float(y_chk.max()) < hours_max * 0.2:
                raise ValueError("Target scale differs from saved bundle; switching to fresh CV fit.")
        except KeyError:
            pass

    test_ids = test_df["project_id"].copy()
    test_sub = test_df.reindex(columns=raw_cols)

    Xte_views = pipe.transform(test_sub)
    n_models = len(model_names)
    test_log = np.zeros((len(test_sub), n_models))

    for m_idx, name in enumerate(model_names):
        if weights[m_idx] <= 1e-6 or not trained.get(name):
            continue
        model_list = trained[name]
        bag_preds = np.zeros(len(test_sub))
        for view_type, mdl in model_list:
            bag_preds += predict_single_model(
                view_type, mdl, Xte_views, log_y_min, log_y_max
            )
        test_log[:, m_idx] = bag_preds / len(model_list)

    calib_a = float(bundle.get("calib_a", 1.0))
    calib_b = float(bundle.get("calib_b", 0.0))
    pred_log = np.clip(calib_a * (test_log @ weights) + calib_b, log_y_min, log_y_max)
    preds = np.expm1(pred_log).clip(hours_min, hours_max)
    preds = np.nan_to_num(preds, nan=hours_min, posinf=hours_max, neginf=hours_min)
    return pd.DataFrame({"project_id": test_ids, "hours_spent": preds})


def main():
    test_df = pd.read_csv("test.csv")

    try:
        bundle = joblib.load(MODEL_PATH)
        print("Loaded model_bundle.joblib")
        out = _predict_with_bundle(bundle, test_df)
    except Exception as exc:
        print(f"Fallback ({exc}): training fresh from train.csv")
        train_df = pd.read_csv("train.csv")
        out = _fallback_predict(train_df, test_df, n_splits=5)

    out["hours_spent"] = np.round(out["hours_spent"], 4)
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(out)} predictions to predictions.csv")


if __name__ == "__main__":
    main()
