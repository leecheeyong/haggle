# Kaggle Hours Prediction - Final Pipeline

## What This Does
Predicts how many hours a developer spent on a GitHub project based on repository metadata (commits, lines of code, languages, etc.).

## The Problem
- **Training data**: 4,500 projects with known hours
- **Test data**: 100 projects (hidden hours) - scored on Kaggle
- **Metric**: RMSLE (Root Mean Squared Log Error) - lower is better
- **Challenge**: Severe distribution shift between training and live test data

## My Solution: Optimized from Baseline (ff450fc)

### 1. Feature Engineering (Lean)
Created ~100 meaningful features from raw GitHub data (fewer than original to reduce overfitting):
- **Code activity**: real lines added, commits per day, consistency metrics
- **Project polish**: has tests, CI, Docker, docs, live site
- **Asset effort**: game assets, images, 3D models scaled by size
- **Team signals**: multiple authors, PRs, issues, stars per commit
- **Clone/AI detection**: discounts for tutorials, templates, AI-generated code
- **Log transforms**: on 10 key skewed numeric features
- **Group medians**: vs project_category for lines_of_code, asset_size_mb

### 2. Three Model Views (Leak-Free)
Each fold gets fresh feature engineering - no data leakage:

| View | For Models | Contents |
|------|-----------|----------|
| **Tree** | ExtraTrees | Top ~100 features + one-hot encoded categories |
| **HGB** | HistGradientBoosting | ~130 numeric + 4 native categorical columns |
| **QT** | KernelRidge | ~130 numeric + 4 target-encoded categories |

### 3. Four Diverse Models (Learned SLSQP Blending)
| Model | Type | Key Params |
|-------|------|------------|
| ExtraTrees | Tree ensemble | 250 trees, min_samples_leaf=2 |
| HistGB_Native | Gradient boosting | lr=0.03, 500 iter, leaf=31 |
| HistGB_Deep | Gradient boosting | lr=0.02, 550 iter, leaf=47 |
| KernelRidge | Kernel method | Laplacian, alpha=0.5, add_indicator=True |

**Learned weights (SLSQP + bootstrap)**: ExtraTrees=0.41, HistGB_Native=0.25, HistGB_Deep=0.15, KernelRidge=0.18

### 4. Critical Fixes Only (From Baseline ff450fc)
- ✅ **Unseen categories**: "missing" category included so live data never crashes
- ✅ **Native categoricals**: `categorical_features="from_dtype"` for HistGB
- ✅ **add_indicator=True**: Kept for KernelRidge (helps live score)
- ✅ **TargetEncoder with CV**: 5-fold inside each fold, no leakage
- ✅ **StratifiedKFold**: 10-fold by quantile-binned target

### 5. Validation Strategy
- **10-Fold Stratified CV**: 0.6538 RMSLE
- **Holdout (20%)**: 0.6384 RMSLE
- **Bagged retrain**: 16 models total (1 ET + 5 each HGB + 5 KR)
- **Bundle size**: 23.5 MB (under 30 MB limit)

## Results
| Metric | Score |
|--------|-------|
| 10-Fold Stratified OOF (SLSQP) | **0.6538** |
| Holdout | 0.6384 |
| Baseline (ff450fc) OOF | 0.6557 |

## Files for Submission
```
/vercel/
├── pipeline_utils.py    # Feature engineering + 3-view pipeline (compare version)
├── train.py             # 10-fold Stratified CV + bagged retrain with SLSQP
├── predict.py           # Dual-path: bundle + 5-fold fallback
├── model_bundle.joblib  # Trained models (23.5 MB)
├── train.csv            # Training data
└── requirements.txt     # Dependencies
```

## Why This Works
1. **Lean features** - Fewer features than original baseline, less overfitting
2. **Learned blending** - SLSQP with bootstrap finds optimal convex weights
3. **Diversity** - 4 different algorithms capture different patterns
4. **Leak-proof** - Fresh pipeline per fold, no target leakage
5. **Shift-robust** - Critical fixes handle unseen live categories gracefully
6. **Compact** - 16 bagged models, fits in 30 MB limit

## To Run
```bash
cd /vercel
python train.py    # Retrain (takes ~4 min)
python predict.py  # Generate predictions.csv
```

## Key Changes from Baseline
- Removed: CatBoost, MLP, SVR, Huber, RidgeQT (overfitting on train)
- Removed: ship_polish, churn_effort, extra log features (noise)
- Kept: add_indicator for KernelRidge (critical for live score)
- Changed: Equal weights → SLSQP learned weights
- Changed: KFold → StratifiedKFold (better target distribution per fold)