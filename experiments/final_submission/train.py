"""Train the final equal-weight 4-model ensemble on all of train.csv."""
from __future__ import annotations

import os
import time

import joblib
import pandas as pd

from pipeline_utils import fit_bundle


def main() -> None:
    t0 = time.time()
    train_df = pd.read_csv("train.csv")
    print(f"Training on {len(train_df)} rows ...", flush=True)
    bundle = fit_bundle(train_df, seed=42)
    joblib.dump(bundle, "model_bundle.joblib", compress=3, protocol=4)
    size_mb = os.path.getsize("model_bundle.joblib") / 1e6
    print(
        f"Saved model_bundle.joblib ({size_mb:.1f} MB) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
