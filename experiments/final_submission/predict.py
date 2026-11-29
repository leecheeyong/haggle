"""Predict reviewer-approved hours for test.csv."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from pipeline_utils import fit_bundle, predict_bundle

MODEL_PATH = "model_bundle.joblib"


def main() -> None:
    test_df = pd.read_csv("test.csv")

    try:
        bundle = joblib.load(MODEL_PATH)
        print("Loaded model_bundle.joblib")
        out = predict_bundle(bundle, test_df)
    except Exception as exc:  # missing/incompatible bundle: retrain as a fallback
        print(f"Fallback: training from train.csv ({type(exc).__name__}: {exc})")
        train_df = pd.read_csv("train.csv")
        bundle = fit_bundle(train_df, seed=42)
        out = predict_bundle(bundle, test_df)

    out["hours_spent"] = np.round(out["hours_spent"].astype(float), 4)
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(out)} predictions to predictions.csv")


if __name__ == "__main__":
    main()
