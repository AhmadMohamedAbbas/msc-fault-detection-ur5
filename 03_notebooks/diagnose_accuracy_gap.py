#!/usr/bin/env python3
# diagnose_accuracy_gap_fixed.py
# Diagnose why XGBoost accuracy dropped to 0.4648.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import joblib
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("="*70)
print("DIAGNOSING XGBoost ACCURACY GAP (FIXED)")
print("="*70)

# --- 1. Labels ---
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']
y_test = split_a['y_test']

print("\n[1] LABEL CHECK")
print(f"   y_test dtype: {y_test.dtype}")
print(f"   y_test unique values: {np.unique(y_test)}")
print(f"   y_test shape: {y_test.shape}")

# --- 2. Model ---
xgb_model = joblib.load(XGB_MODEL_PATH)

# --- PATCH MISSING ATTRIBUTES ---
if not hasattr(xgb_model, 'use_label_encoder'):
    xgb_model.use_label_encoder = False
if not hasattr(xgb_model, 'gpu_id'):
    xgb_model.gpu_id = 0
if not hasattr(xgb_model, 'predictor'):
    xgb_model.predictor = 'cpu_predictor'
if not hasattr(xgb_model, 'nthread'):
    xgb_model.nthread = -1

print("\n[2] MODEL PROPERTIES")
print(f"   Model class: {type(xgb_model)}")
print(f"   Model has attribute 'classes_': {hasattr(xgb_model, 'classes_')}")
if hasattr(xgb_model, 'classes_'):
    print(f"   Model classes_: {xgb_model.classes_}")

# Try to get stored feature names
try:
    booster = xgb_model.get_booster()
    trained_feature_names = booster.feature_names
    print(f"   Booster has stored feature names: {trained_feature_names is not None}")
    if trained_feature_names:
        print(f"   Model's first 5 feature names: {trained_feature_names[:5]}")
        print(f"   Model's total stored features: {len(trained_feature_names)}")
except Exception as e:
    print(f"   Could not extract feature names: {e}")

print(f"   Model n_features_in_ (sklearn): {getattr(xgb_model, 'n_features_in_', 'unknown')}")
print(f"   X_test.shape: {X_test.shape}")

# --- 3. Current parquet feature order ---
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
print("\n[3] CURRENT PARQUET FEATURES")
print(f"   First 5 features: {feature_cols[:5]}")
print(f"   Total features: {len(feature_cols)}")

# --- 4. Check for mismatches (if we have feature names) ---
if trained_feature_names:
    mismatch = any(trained_feature_names[i] != feature_cols[i] for i in range(min(5, len(trained_feature_names), len(feature_cols))))
    if mismatch:
        print("\n[4] ⚠️ FEATURE ORDER MISMATCH DETECTED!")
        print("   The model's stored feature names differ from the current parquet.")
        print("   This confirms the alignment bug.")
    else:
        print("\n[4] ✅ Feature order matches the current parquet.")
else:
    print("\n[4] ⚠️ No stored feature names in model. Cannot verify order.")

# --- 5. Raw predictions (with patching) ---
scaler = joblib.load(SCALER_PATH)
X_test_scaled = scaler.transform(X_test)

try:
    preds = xgb_model.predict(X_test_scaled)
except AttributeError as e:
    print(f"\n[5] PREDICT FAILED: {e}")
    print("   Trying alternative predict_proba...")
    proba = xgb_model.predict_proba(X_test_scaled)
    preds = np.argmax(proba, axis=1)

print("\n[5] RAW PREDICTIONS")
print(f"   First 10 predictions: {preds[:10]}")
print(f"   First 10 true labels:  {y_test[:10]}")
print(f"   Predicted dtype: {preds.dtype}")
print(f"   Unique predictions: {np.unique(preds)}")
print(f"   True unique labels:  {np.unique(y_test)}")

# --- 6. Encode true labels to integers and compute accuracy ---
print("\n[6] ENCODING LABELS AND COMPUTING ACCURACY")
# Use the same mapping as training: alphabetical order of unique labels
unique_labels = np.unique(y_test)
print(f"   Sorted unique labels: {unique_labels}")
le = LabelEncoder()
le.fit(unique_labels)  # This will assign integers in alphabetical order
y_test_enc = le.transform(y_test)

# Check if the model's predictions are in the same range
print(f"   y_test_enc unique values: {np.unique(y_test_enc)}")
print(f"   Predictions min/max: {preds.min()}, {preds.max()}")

if set(np.unique(y_test_enc)) == set(np.unique(preds)):
    # Labels match, compute accuracy
    acc = (preds == y_test_enc).mean()
    print(f"\n   ✅ Accuracy (after label encoding): {acc:.4f}")
    print(f"   Expected: 0.9334")
    print(f"   Difference: {abs(acc - 0.9334):.4f}")
    if abs(acc - 0.9334) < 0.01:
        print("   ✅ Model is trustworthy! The problem was label encoding mismatch.")
        print("   Recommendation: decode predictions to strings when comparing to y_test.")
    else:
        print("   ⚠️ Accuracy still doesn't match expected. Other issues may exist.")
else:
    print("   ⚠️ Predictions and encoded labels do not have the same class set!")
    print(f"      Predictions classes: {set(np.unique(preds))}")
    print(f"      Encoded labels classes: {set(np.unique(y_test_enc))}")
    print("      This is a serious misalignment. The model may have been trained on different labels.")

print("\n" + "="*70)
print("DIAGNOSIS COMPLETE")
print("="*70)
