#!/usr/bin/env python3
# diagnose_data_model_vintage.py
# Check timestamps, training accuracy, and data sanity to confirm model/data mismatch.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import joblib
import os
import datetime
from sklearn.metrics import accuracy_score

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_label_mapping.joblib")

print("="*70)
print("DIAGNOSE DATA-MODEL VINTAGE MISMATCH")
print("="*70)

# --- 1. File timestamps ---
print("\n[1] FILE MODIFICATION TIMESTAMPS")
for label, path in [
    ("Model (XGBoost)", XGB_MODEL_PATH),
    ("Split (train/test)", SPLIT_PATH),
    ("Scaler", SCALER_PATH),
    ("Feature parquet", FEATURES_PATH)
]:
    if os.path.exists(path):
        mtime = os.path.getmtime(path)
        print(f"   {label:20s}: {datetime.datetime.fromtimestamp(mtime)}")
    else:
        print(f"   {label:20s}: FILE NOT FOUND — {path}")

# --- 2. Load data and model ---
print("\n[2] LOADING DATA AND MODEL")
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_train, y_train = split_a['X_train'], split_a['y_train']
X_test, y_test = split_a['X_test'], split_a['y_test']

scaler = joblib.load(SCALER_PATH)
xgb_model = joblib.load(XGB_MODEL_PATH)

# Patch the model (if needed)
if not hasattr(xgb_model, 'use_label_encoder'):
    xgb_model.use_label_encoder = False
if not hasattr(xgb_model, 'gpu_id'):
    xgb_model.gpu_id = 0
if not hasattr(xgb_model, 'predictor'):
    xgb_model.predictor = 'cpu_predictor'
if not hasattr(xgb_model, 'nthread'):
    xgb_model.nthread = -1

# --- 3. Model accuracy on its own training data ---
print("\n[3] MODEL ACCURACY ON ITS OWN TRAINING DATA")
label_map = joblib.load(LABEL_MAP_PATH)

X_train_scaled = scaler.transform(X_train)
train_preds = xgb_model.predict(X_train_scaled)
train_preds_decoded = np.array([label_map[p] for p in train_preds])
train_acc = accuracy_score(y_train, train_preds_decoded)

print(f"   Training accuracy: {train_acc:.4f}")

# --- 4. Model accuracy on test data (using same mapping) ---
X_test_scaled = scaler.transform(X_test)
test_preds = xgb_model.predict(X_test_scaled)
test_preds_decoded = np.array([label_map[p] for p in test_preds])
test_acc = accuracy_score(y_test, test_preds_decoded)

print(f"   Test accuracy:     {test_acc:.4f}")
print(f"   Expected test accuracy (Table 4.11): 0.9334")

# --- 5. Sanity checks on data ---
print("\n[4] DATA SANITY")
print(f"   X_train shape: {X_train.shape}")
print(f"   X_train sample row 0, first 10 values: {X_train[0][:10]}")
print(f"   Number of NaNs in X_train: {np.isnan(X_train).sum()}")
print(f"   Number of Infs in X_train: {np.isinf(X_train).sum()}")

# --- 6. Interpretation ---
print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)

if train_acc < 0.90:
    print("❌ Training accuracy is low (<0.90).")
    print("   This confirms the model and this split file were never matched.")
    print("   → The split file was likely regenerated AFTER the model was trained.")
    print("   → Solution: Regenerate the split from the current parquet using the original split logic (same random seed, grouped by recording).")
else:
    print("✅ Training accuracy is high (>0.90).")
    print("   The model works on its own training data, but test accuracy is low.")
    print("   → The test split may be corrupted or incorrectly ordered.")
    print("   → Check that X_test is in the same feature order as X_train and that the split respects the recording-level grouping.")

# Check timestamps
print("\n[5] TIMESTAMP ANALYSIS")
model_time = os.path.getmtime(XGB_MODEL_PATH) if os.path.exists(XGB_MODEL_PATH) else 0
split_time = os.path.getmtime(SPLIT_PATH) if os.path.exists(SPLIT_PATH) else 0
parquet_time = os.path.getmtime(FEATURES_PATH) if os.path.exists(FEATURES_PATH) else 0

if split_time > model_time:
    print("⚠️ The split file is newer than the model file.")
    print("   → The model was trained on an older version of the data.")
    print("   → Regenerating the split from the current parquet with the same random seed and grouping logic should restore alignment.")
elif parquet_time > model_time:
    print("⚠️ The parquet file is newer than the model file.")
    print("   → The feature matrix was regenerated after training, possibly changing feature order.")
    print("   → Reorder the test features to match the model's expected order, or retrain the model on the current data.")
else:
    print("✅ Timestamps are consistent.")

print("\n" + "="*70)
print("DIAGNOSIS COMPLETE")
print("="*70)
