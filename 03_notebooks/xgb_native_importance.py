#!/usr/bin/env python3
# xgb_native_importance.py
# Verified XGBoost native feature importance (no scaler, raw features).

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.metrics import accuracy_score

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("="*70)
print("XGBoost NATIVE FEATURE IMPORTANCE (VERIFIED)")
print("="*70)

# Load data
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test, y_test = split_a['X_test'], split_a['y_test']

# Load model
model = joblib.load(XGB_MODEL_PATH)

# Patch missing attributes
if not hasattr(model, 'use_label_encoder'):
    model.use_label_encoder = False
if not hasattr(model, 'gpu_id'):
    model.gpu_id = 0
if not hasattr(model, 'predictor'):
    model.predictor = 'cpu_predictor'
if not hasattr(model, 'nthread'):
    model.nthread = -1

# Sanity check: verify accuracy first
label_map = {name: i for i, name in enumerate(sorted(set(y_test)))}
inv_label_map = {v: k for k, v in label_map.items()}
preds = np.array([inv_label_map[i] for i in model.predict(X_test)])
acc = accuracy_score(y_test, preds)
print(f"Sanity check — test accuracy: {acc:.4f} (expected 0.9334)")
assert abs(acc - 0.9334) < 0.001, "STOP: model/data mismatch — do not trust importance below"

# Load feature names
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label','fault_type','severity','source','source_file']]
assert len(feature_cols) == X_test.shape[1], f"Feature count mismatch: {len(feature_cols)} vs {X_test.shape[1]}"

# Get native importance
importance = model.feature_importances_
imp_df = pd.DataFrame({'feature': feature_cols, 'importance': importance}) \
    .sort_values('importance', ascending=False).reset_index(drop=True)
imp_df['rank'] = imp_df.index + 1
imp_df.to_csv(os.path.join(PROJECT_ROOT, "05_results/xgb_native_importance_verified.csv"), index=False)

te_count_20 = imp_df.head(20)['feature'].str.startswith('te_').sum()
te_count_10 = imp_df.head(10)['feature'].str.startswith('te_').sum()
print(f"\nXGBoost native importance — TE in top 20: {te_count_20}/20 ({te_count_20/20*100:.0f}%)")
print(f"XGBoost native importance — TE in top 10: {te_count_10}/10 ({te_count_10/10*100:.0f}%)")
print("\nTop 20 features:")
print(imp_df.head(20)[['rank','feature','importance']].to_string(index=False))

print("\n✅ Script complete.")
