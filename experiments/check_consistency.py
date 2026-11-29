"""Check train/predict feature consistency, dtypes, and unseen categories."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

LAB = Path(__file__).resolve().parent / "pipeline_lab.py"


def main():
    df = C.load_train()
    mod = C.load_module(LAB, "lab_consistency")
    # small slice keeps this quick
    sub = df.iloc[:1200].reset_index(drop=True)
    y = np.log1p(sub["hours_spent"].values)
    cols = C.raw_feature_cols(sub, mod)
    train_sub = sub[cols].copy()
    # simulate test.csv: same columns minus the three label columns and id
    test_sub = sub.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"]).copy()
    test_cols = C.raw_feature_cols(test_sub, mod)
    print("train raw cols == test raw cols:", cols == test_cols, len(cols), len(test_cols))
    print("missing in test:", sorted(set(cols) - set(test_cols)))
    print("extra in test:", sorted(set(test_cols) - set(cols)))

    pipe = mod.DualViewPipeline(imp_threshold=0.0008)
    Xtr = pipe.fit_transform(train_sub, y, seed=7)
    Xte = pipe.transform(test_sub[cols])
    for i, name in enumerate(["tree", "hgb", "qt"]):
        print(
            f"{name}: columns identical={list(Xtr[i].columns)==list(Xte[i].columns)}, "
            f"dtypes identical={list(Xtr[i].dtypes.astype(str))==list(Xte[i].dtypes.astype(str))}, "
            f"shapes={Xtr[i].shape}/{Xte[i].shape}"
        )

    # unseen categories in a fake test
    fake = test_sub[cols].copy()
    for c, val in [
        ("primary_language", "brand_new_lang"),
        ("framework", "brand_new_framework"),
        ("hosting_type", "brand_new_host"),
        ("project_category", "brand_new_cat"),
    ]:
        fake.loc[fake.index[:5], c] = val
    Xfake = pipe.transform(fake)
    print("unseen-category transform completed:", [x.shape for x in Xfake])
    for i, name in enumerate(["tree", "hgb", "qt"]):
        print(f"  {name} finite:", np.isfinite(Xfake[i].select_dtypes(include=[np.number])).all().all())

    # bundle round-trip
    import joblib
    import tempfile

    bundle = {
        "pipe": pipe,
        "raw_cols": cols,
        "log_y_min": float(y.min()),
        "log_y_max": float(y.max()),
        "hours_min": float(sub["hours_spent"].min()),
    }
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "b.joblib"
        joblib.dump(bundle, p, compress=3)
        b2 = joblib.load(p)
        Xb = b2["pipe"].transform(test_sub[cols])
        print("bundle round-trip shapes:", [x.shape for x in Xb])
        print("bundle size MB:", round(p.stat().st_size / 1e6, 2))


if __name__ == "__main__":
    main()
