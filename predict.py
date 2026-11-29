import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from pipeline_utils import (
    CAT_COLS,
    EXCLUDED_COLS,
    HOURS_CAP,
    DualViewPipeline,
    get_fold_models,
    learn_blend_weights,
)

MODEL_PATH = "model_bundle.joblib"


def _fallback_predict(train_df, test_df, n_splits=5):
    """Fast, shift-resistant fallback using the exact same L2-diversified blend
    if Python version differs between local sandbox and grader."""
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

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=1)
    model_names = [n for n, _, _ in get_fold_models(1)]
    n_models = len(model_names)
    oof_log = np.zeros((len(train_sub), n_models))
    test_log = np.zeros((len(test_sub), n_models))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_sub)):
        tr_df = train_sub.iloc[tr_idx].reset_index(drop=True)
        va_df = train_sub.iloc[va_idx].reset_index(drop=True)
        y_tr = log_y[tr_idx]

        pipe = DualViewPipeline(imp_threshold=0.0008)
        Xtr_tree, Xtr_hgb, Xtr_qt = pipe.fit_transform(tr_df, y_tr, seed=42 + fold)
        Xva_tree, Xva_hgb, Xva_qt = pipe.transform(va_df)
        Xte_tree, Xte_hgb, Xte_qt = pipe.transform(test_sub)

        for m_idx, (name, view_type, model) in enumerate(get_fold_models(42 + fold)):
            if view_type == "tree":
                model.fit(Xtr_tree.to_numpy(), y_tr)
                oof_log[va_idx, m_idx] = model.predict(Xva_tree.to_numpy())
                test_log[:, m_idx] += model.predict(Xte_tree.to_numpy()) / n_splits
            elif view_type == "hgb":
                model.fit(Xtr_hgb, y_tr)
                oof_log[va_idx, m_idx] = model.predict(Xva_hgb)
                test_log[:, m_idx] += model.predict(Xte_hgb) / n_splits
            elif view_type == "hgb_poisson":
                model.fit(Xtr_hgb, np.expm1(y_tr))
                oof_log[va_idx, m_idx] = np.log1p(
                    np.clip(model.predict(Xva_hgb), 0, None)
                )
                test_log[:, m_idx] += (
                    np.log1p(np.clip(model.predict(Xte_hgb), 0, None)) / n_splits
                )
            elif view_type == "cboost":
                model.fit(Xtr_hgb, y_tr, cat_features=CAT_COLS, verbose=False)
                oof_log[va_idx, m_idx] = model.predict(Xva_hgb)
                test_log[:, m_idx] += model.predict(Xte_hgb) / n_splits
            else:
                model.fit(Xtr_qt.to_numpy(), y_tr)
                oof_log[va_idx, m_idx] = model.predict(Xva_qt.to_numpy())
                test_log[:, m_idx] += model.predict(Xte_qt.to_numpy()) / n_splits

    best_w, _ = learn_blend_weights(oof_log, log_y)
    pred_log = np.clip(test_log @ best_w, np.min(log_y), np.max(log_y))
    preds = np.expm1(pred_log).clip(min_h, HOURS_CAP)
    preds = np.nan_to_num(preds, nan=min_h, posinf=HOURS_CAP, neginf=min_h)
    return pd.DataFrame({"project_id": test_ids, "hours_spent": preds})


def _predict_with_bundle(bundle, test_df):
    pipe = bundle["pipe"]
    trained = bundle["trained"]
    weights = bundle["weights"]
    model_names = bundle["model_names"]
    raw_cols = bundle["raw_cols"]
    log_y_min = bundle["log_y_min"]
    log_y_max = bundle["log_y_max"]
    hours_min = bundle["hours_min"]

    test_ids = test_df["project_id"].copy()
    test_sub = test_df[raw_cols].copy()

    Xte_tree, Xte_hgb, Xte_qt = pipe.transform(test_sub)
    n_models = len(model_names)
    test_log = np.zeros((len(test_sub), n_models))

    for m_idx, name in enumerate(model_names):
        if weights[m_idx] == 0.0 or not trained.get(name):
            continue
        model_list = trained[name]
        bag_preds = np.zeros(len(test_sub))
        for view_type, mdl in model_list:
            if view_type == "tree":
                bag_preds += mdl.predict(Xte_tree.to_numpy())
            elif view_type == "hgb":
                bag_preds += mdl.predict(Xte_hgb)
            elif view_type == "hgb_poisson":
                bag_preds += np.log1p(np.clip(mdl.predict(Xte_hgb), 0, None))
            elif view_type == "cboost":
                bag_preds += mdl.predict(Xte_hgb)
            else:
                bag_preds += mdl.predict(Xte_qt.to_numpy())
        test_log[:, m_idx] = bag_preds / len(model_list)

    pred_log = np.clip(test_log @ weights, log_y_min, log_y_max)
    preds = np.expm1(pred_log).clip(hours_min, HOURS_CAP)
    preds = np.nan_to_num(preds, nan=hours_min, posinf=HOURS_CAP, neginf=hours_min)
    return pd.DataFrame({"project_id": test_ids, "hours_spent": preds})


def main():
    test_df = pd.read_csv("test.csv")

    try:
        bundle = joblib.load(MODEL_PATH)
        print("Loaded model_bundle.joblib")
        out = _predict_with_bundle(bundle, test_df)
    except Exception:
        print("Fallback: training from train.csv")
        train_df = pd.read_csv("train.csv")
        out = _fallback_predict(train_df, test_df, n_splits=5)

    out["hours_spent"] = np.round(out["hours_spent"], 4)
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(out)} predictions to predictions.csv")


if __name__ == "__main__":
    main()
