import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_log_error

from predict import (
    FeaturePipeline,
    get_fold_models,
    CatHGBWrapper,
    CAT_COLS,
    learn_blend_weights,
    rmsle_log,
    HOURS_CAP,
)

N_FOLDS = 5
N_REPEATS = 2
N_SPLITS = N_FOLDS * N_REPEATS  # 10 folds
SEED = 1


def load_dev_vault():
    df = pd.read_csv("train.csv")
    y = df["hours_spent"].values
    strata = pd.qcut(y, q=5, labels=False, duplicates="drop")
    dev_df, vault_df = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=strata
    )
    dev_df = dev_df.reset_index(drop=True)
    vault_df = vault_df.reset_index(drop=True)
    assert len(dev_df) == 3600 and len(vault_df) == 900, (len(dev_df), len(vault_df))
    return dev_df, vault_df


def fold_models_views(tr_num, tr_cat, y_tr, seed_offset=42):
    views = []
    for name, mode, model in get_fold_models(seed_offset):
        if mode == "nan_ok":
            wrapped = CatHGBWrapper(model, None, CAT_COLS)
            wrapped.fit(tr_num, tr_cat, y_tr)
            views.append((name, mode, wrapped))
        else:
            views.append((name, mode, model))
    return views


def predict_views(views, X_num, X_cat):
    n = len(X_num)
    out = np.zeros((n, len(views)))
    for m_idx, (name, mode, model) in enumerate(views):
        if mode == "filled":
            imp = SimpleImputer(strategy="median")
            # imp fitted on train in the CV loop; here model is raw -> caller handles
            raise RuntimeError("use cv_evaluate for filled mode")
        if mode == "nan_ok":
            out[:, m_idx] = model.predict(X_num, X_cat)
        else:
            out[:, m_idx] = model.predict(X_num)
    return out


def cv_evaluate(df, y_log, drop_cols=(), flags=None, verbose=False):
    """Repeated Stratified 5-Fold CV (2 x 5 = 10 folds) on df. All fitting
    strictly inside folds. Returns OOF log-preds, per-fold RMSLE per model,
    blend weights, and blended OOF RMSLE."""
    if flags is None:
        flags = {}
    strata = pd.qcut(df_y := None, q=5, labels=False, duplicates="drop") if False else None
    y = np.asarray(y_log)
    skf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    strata = pd.qcut(y, q=5, labels=False, duplicates="drop")
    n_models = len(get_fold_models(1))
    oof_log = np.zeros((len(df), n_models))
    fold_rmsle = np.zeros((N_SPLITS, n_models))

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(df, strata)):
        tr_df = df.iloc[tr_idx].reset_index(drop=True)
        va_df = df.iloc[va_idx].reset_index(drop=True)
        y_tr = y[tr_idx]
        y_va = y[va_idx]
        lo, hi = float(y_tr.min()), float(y_tr.max())

        pipe = FeaturePipeline(**flags)
        Xtr_num, Xtr_cat = pipe.fit_transform(tr_df, y_tr)
        Xva_num, Xva_cat = pipe.transform(va_df)
        if drop_cols:
            Xtr_num = Xtr_num.drop(columns=drop_cols, errors="ignore")
            Xva_num = Xva_num.drop(columns=drop_cols, errors="ignore")
        # Drop per-fold constant columns (HGB binning crashes on them).
        const_cols = [c for c in Xtr_num.columns if Xtr_num[c].nunique() <= 1]
        if const_cols:
            Xtr_num = Xtr_num.drop(columns=const_cols)
            Xva_num = Xva_num.drop(columns=const_cols)

        views = fold_models_views(Xtr_num, Xtr_cat, y_tr, seed_offset=42 + fold_idx)

        for m_idx, (name, mode, model) in enumerate(views):
            if mode == "filled":
                imp = SimpleImputer(strategy="median")
                model.fit(imp.fit_transform(Xtr_num), y_tr)
                pred = model.predict(imp.transform(Xva_num))
            elif mode == "nan_ok":
                pred = model.predict(Xva_num, Xva_cat)
            else:
                model.fit(Xtr_num, y_tr)
                pred = model.predict(Xva_num)
            pred = np.clip(pred, lo, hi)
            oof_log[va_idx, m_idx] = pred
            fold_rmsle[fold_idx, m_idx] = rmsle_log(pred, y_va)
            if verbose:
                print(
                    f"  fold {fold_idx} {name:<14} RMSLE: {fold_rmsle[fold_idx, m_idx]:.4f}"
                )

    weights, oof_rmsle = learn_blend_weights(oof_log, y)
    return oof_log, fold_rmsle, weights, oof_rmsle


def permutation_importance(df, y_log, flags=None, n_features_cap=None):
    """Exact RMSLE permutation importance out of fold. Returns DataFrame with
    mean gain and std across the 10 folds (higher = more important)."""
    if flags is None:
        flags = {}
    y = np.asarray(y_log)
    skf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    strata = pd.qcut(y, q=5, labels=False, duplicates="drop")
    n_models = len(get_fold_models(1))

    # First pass: OOF + blend weights (unshuffled baseline per fold)
    oof_log = np.zeros((len(df), n_models))
    fold_rmsle_base = np.zeros(N_SPLITS)
    folds = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(df, strata)):
        tr_df = df.iloc[tr_idx].reset_index(drop=True)
        va_df = df.iloc[va_idx].reset_index(drop=True)
        y_tr = y[tr_idx]
        y_va = y[va_idx]
        lo, hi = float(y_tr.min()), float(y_tr.max())

        pipe = FeaturePipeline(**flags)
        Xtr_num, Xtr_cat = pipe.fit_transform(tr_df, y_tr)
        Xva_num, Xva_cat = pipe.transform(va_df)
        const_cols = [c for c in Xtr_num.columns if Xtr_num[c].nunique() <= 1]
        if const_cols:
            Xtr_num = Xtr_num.drop(columns=const_cols)
            Xva_num = Xva_num.drop(columns=const_cols)
        views = fold_models_views(Xtr_num, Xtr_cat, y_tr, seed_offset=42 + fold_idx)

        base_pred = np.zeros(len(y_va))
        fold_models = []
        for m_idx, (name, mode, model) in enumerate(views):
            if mode == "filled":
                imp = SimpleImputer(strategy="median")
                model.fit(imp.fit_transform(Xtr_num), y_tr)
                pred = model.predict(imp.transform(Xva_num))
                fold_models.append(("filled", model, imp))
            elif mode == "nan_ok":
                pred = model.predict(Xva_num, Xva_cat)
                fold_models.append(("nan_ok", model, None))
            else:
                model.fit(Xtr_num, y_tr)
                pred = model.predict(Xva_num)
                fold_models.append(("qt", model, None))
            pred = np.clip(pred, lo, hi)
            oof_log[va_idx, m_idx] = pred
            base_pred += pred  # placeholder, replaced by blend below
        folds.append((y_va, lo, hi, Xva_num, Xva_cat, fold_models))

    weights, _ = learn_blend_weights(oof_log, y)
    # base RMSLE per fold using blend
    for fold_idx, (y_va, lo, hi, Xva_num, Xva_cat, fold_models) in enumerate(folds):
        blended = np.zeros(len(y_va))
        for mode, model, imp in fold_models:
            if mode == "filled":
                p = model.predict(imp.transform(Xva_num))
            elif mode == "nan_ok":
                p = model.predict(Xva_num, Xva_cat)
            else:
                p = model.predict(Xva_num)
            blended += p  # placeholder
        # recompute properly with weights
        preds = np.zeros((len(y_va), n_models))
        for m_idx, (mode, model, imp) in enumerate(fold_models):
            if mode == "filled":
                preds[:, m_idx] = model.predict(imp.transform(Xva_num))
            elif mode == "nan_ok":
                preds[:, m_idx] = model.predict(Xva_num, Xva_cat)
            else:
                preds[:, m_idx] = model.predict(Xva_num)
        blended = np.clip(preds @ weights, lo, hi)
        fold_rmsle_base[fold_idx] = rmsle_log(blended, y_va)

    feature_names = folds[0][3].columns.tolist()
    gains = np.zeros((N_SPLITS, len(feature_names)))
    for fold_idx, (y_va, lo, hi, Xva_num, Xva_cat, fold_models) in enumerate(folds):
        preds_base = np.zeros((len(y_va), n_models))
        for m_idx, (mode, model, imp) in enumerate(fold_models):
            if mode == "filled":
                preds_base[:, m_idx] = model.predict(imp.transform(Xva_num))
            elif mode == "nan_ok":
                preds_base[:, m_idx] = model.predict(Xva_num, Xva_cat)
            else:
                preds_base[:, m_idx] = model.predict(Xva_num)
        base_blend = np.clip(preds_base @ weights, lo, hi)
        base_rmsle = rmsle_log(base_blend, y_va)
        for f_idx, col in enumerate(feature_names):
            Xva_shuf = Xva_num.copy()
            Xva_shuf[col] = np.random.default_rng(SEED + fold_idx).permutation(
                Xva_shuf[col].values
            )
            preds = np.zeros((len(y_va), n_models))
            for m_idx, (mode, model, imp) in enumerate(fold_models):
                if mode == "filled":
                    preds[:, m_idx] = model.predict(imp.transform(Xva_shuf))
                elif mode == "nan_ok":
                    preds[:, m_idx] = model.predict(Xva_shuf, Xva_cat)
                else:
                    preds[:, m_idx] = model.predict(Xva_shuf)
            shuf_blend = np.clip(preds @ weights, lo, hi)
            gains[fold_idx, f_idx] = rmsle_log(shuf_blend, y_va) - base_rmsle

    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_gain": gains.mean(axis=0),
            "std_gain": gains.std(axis=0),
        }
    ).sort_values("mean_gain", ascending=False)
    return imp_df, fold_rmsle_base.mean()


def vault_evaluate(dev_df, vault_df, y_dev_log, drop_cols=(), flags=None):
    """Single end-of-protocol vault evaluation (never used for decisions)."""
    if flags is None:
        flags = {}
    y_dev = np.asarray(y_dev_log)
    y_va = np.asarray(vault_df["hours_spent"].values)
    y_va_log = np.log1p(y_va)

    pipe = FeaturePipeline(**flags)
    Xtr_num, Xtr_cat = pipe.fit_transform(dev_df, y_dev)
    Xva_num, Xva_cat = pipe.transform(vault_df)
    if drop_cols:
        Xtr_num = Xtr_num.drop(columns=drop_cols, errors="ignore")
        Xva_num = Xva_num.drop(columns=drop_cols, errors="ignore")
    const_cols = [c for c in Xtr_num.columns if Xtr_num[c].nunique() <= 1]
    if const_cols:
        Xtr_num = Xtr_num.drop(columns=const_cols)
        Xva_num = Xva_num.drop(columns=const_cols)

    views = fold_models_views(Xtr_num, Xtr_cat, y_dev, seed_offset=123)
    lo, hi = float(y_dev.min()), float(y_dev.max())
    n_models = len(views)
    preds = np.zeros((len(vault_df), n_models))
    for m_idx, (name, mode, model) in enumerate(views):
        if mode == "filled":
            imp = SimpleImputer(strategy="median")
            model.fit(imp.fit_transform(Xtr_num), y_dev)
            preds[:, m_idx] = model.predict(imp.transform(Xva_num))
        elif mode == "nan_ok":
            preds[:, m_idx] = model.predict(Xva_num, Xva_cat)
        else:
            model.fit(Xtr_num, y_dev)
            preds[:, m_idx] = model.predict(Xva_num)

    # Blend weights are fixed from dev OOF (convex, no vault refit).
    oof_log, _, weights, oof_rmsle = cv_evaluate(dev_df, y_dev, drop_cols, flags)
    blended = np.clip(preds @ weights, lo, hi)
    blended = np.expm1(blended).clip(float(y_dev.min()), HOURS_CAP)
    vault_rmsle = root_mean_squared_log_error(y_va, blended)
    base_models_rmsle = []
    for m_idx, (name, _, _) in enumerate(views):
        p = np.expm1(np.clip(preds[:, m_idx], lo, hi)).clip(float(y_dev.min()), HOURS_CAP)
        base_models_rmsle.append((name, root_mean_squared_log_error(y_va, p)))
    return vault_rmsle, oof_rmsle, base_models_rmsle, weights


def gate(pass_name, base_mean, base_folds, new_mean, new_folds):
    improved_folds = int((base_folds > new_folds).sum())
    accept = (base_mean - new_mean) >= 0.0004 and improved_folds >= 7
    print(
        f"[{pass_name}] mean {base_mean:.5f} -> {new_mean:.5f} "
        f"(delta {base_mean - new_mean:+.5f}) | folds improved "
        f"{improved_folds}/10 -> {'ACCEPT' if accept else 'REJECT'}"
    )
    return accept, new_mean, new_folds


if __name__ == "__main__":
    dev_df, vault_df = load_dev_vault()
    y_dev_log = np.log1p(dev_df["hours_spent"].values)
    y_vault_log = np.log1p(vault_df["hours_spent"].values)

    full_flags = {"use_group_medians": True, "use_flags": True, "use_log1p": True}

    print("=" * 70)
    print("EXPERIMENT 1: baseline (full feature set, 8-model zoo)")
    print("=" * 70)
    oof, folds, weights, base_rmsle = cv_evaluate(
        dev_df, y_dev_log, flags=full_flags, verbose=False
    )
    base_folds = folds.mean(axis=0)
    print(f"Baseline dev OOF blended RMSLE: {base_rmsle:.5f}")
    print(f"Blend weights: {np.round(weights, 4)}")

    all_results = [("baseline", base_rmsle, folds, (), dict(full_flags))]

    print("\n" + "=" * 70)
    print("EXPERIMENT 2: drop group-median features")
    print("=" * 70)
    r2, f2, _, _ = cv_evaluate(
        dev_df,
        y_dev_log,
        flags={"use_group_medians": False, "use_flags": True, "use_log1p": True},
    )
    all_results.append(("no_group_medians", r2, f2, (), {"use_group_medians": False, "use_flags": True, "use_log1p": True}))
    gate("no_group_medians", base_rmsle, folds, r2, f2)

    print("\n" + "=" * 70)
    print("EXPERIMENT 3: drop missingness flags")
    print("=" * 70)
    r3, f3, _, _ = cv_evaluate(
        dev_df,
        y_dev_log,
        flags={"use_group_medians": True, "use_flags": False, "use_log1p": True},
    )
    all_results.append(("no_flags", r3, f3, (), {"use_group_medians": True, "use_flags": False, "use_log1p": True}))
    gate("no_flags", base_rmsle, folds, r3, f3)

    print("\n" + "=" * 70)
    print("EXPERIMENT 4: drop log1p transforms")
    print("=" * 70)
    r4, f4, _, _ = cv_evaluate(
        dev_df,
        y_dev_log,
        flags={"use_group_medians": True, "use_flags": True, "use_log1p": False},
    )
    all_results.append(("no_log1p", r4, f4, (), {"use_group_medians": True, "use_flags": True, "use_log1p": False}))
    gate("no_log1p", base_rmsle, folds, r4, f4)

    best_name, best_mean, best_folds, best_drop, best_flags = max(
        all_results, key=lambda t: -t[1]
    )
    print(f"\nBest pre-pruning config: {best_name} (OOF {best_mean:.5f})")

    print("\n" + "=" * 70)
    print("EXPERIMENT 5: OOF permutation importance pruning on best config")
    print("=" * 70)
    imp_df, base_blend_rmsle = permutation_importance(dev_df, y_dev_log, flags=best_flags)
    pd.set_option("display.width", 200)
    print(imp_df.head(20).to_string(index=False))
    drop_cols = imp_df[
        (imp_df["mean_gain"] <= 0) | (imp_df["std_gain"] >= imp_df["mean_gain"])
    ]["feature"].tolist()
    print(f"Dropping {len(drop_cols)} features: {drop_cols[:15]}")

    print("\n" + "=" * 70)
    print("EXPERIMENT 6: CV with pruned feature set")
    print("=" * 70)
    r6, f6, _, _ = cv_evaluate(dev_df, y_dev_log, drop_cols=tuple(drop_cols), flags=best_flags)
    all_results.append(("pruned", r6, f6, drop_cols, best_flags))
    gate("pruned", best_mean, best_folds, r6, f6)

    final_name, final_mean, final_folds, final_drop, final_flags = max(
        all_results, key=lambda t: -t[1]
    )
    print(f"\nFinal dev config: {final_name} (OOF {final_mean:.5f})")

    print("\n" + "=" * 70)
    print("EXPERIMENT 7: VAULT evaluation (single, final)")
    print("=" * 70)
    vault_rmsle, dev_oof_rmsle, base_rmsles, weights = vault_evaluate(
        dev_df, vault_df, y_dev_log, drop_cols=tuple(final_drop), flags=final_flags
    )
    print(f"Dev OOF RMSLE (final config): {dev_oof_rmsle:.5f}")
    print(f"VAULT RMSLE: {vault_rmsle:.5f}")
    print("Base model vault RMSLEs:")
    for name, s in base_rmsles:
        print(f"  {name:<16} {s:.5f}")
    print(f"Final blend weights: {np.round(weights, 4)}")


def gate(pass_name, base_mean, base_folds, new_mean, new_folds):
    improved_folds = int((base_folds > new_folds).sum())
    accept = (base_mean - new_mean) >= 0.0004 and improved_folds >= 7
    print(
        f"[{pass_name}] mean {base_mean:.5f} -> {new_mean:.5f} "
        f"(delta {base_mean - new_mean:+.5f}) | folds improved "
        f"{improved_folds}/10 -> {'ACCEPT' if accept else 'REJECT'}"
    )
    return accept, new_mean, new_folds
