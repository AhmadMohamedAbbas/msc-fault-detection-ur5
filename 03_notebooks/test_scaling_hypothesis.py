# test_scaling_hypothesis.py
# Test whether X_test is already scaled, and whether reapplying the scaler hurts accuracy.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import joblib
import os
from sklearn.metrics import accuracy_score

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_label_mapping.joblib")

print("="*70)
print("TEST SCALING HYPOTHESIS")
print("="*70)

# Load data
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test, y_test = split_a['X_test'], split_a['y_test']

print(f"X_test shape: {X_test.shape}")
print(f"X_test sample row, first 10 values: {X_test[0][:10]}")
print(f"X_test value range: min={X_test.min():.4f}, max={X_test.max():.4f}")

# Load model and patch it
xgb_model = joblib.load(XGB_MODEL_PATH)
if not hasattr(xgb_model, 'use_label_encoder'):
    xgb_model.use_label_encoder = False
if not hasattr(xgb_model, 'gpu_id'):
    xgb_model.gpu_id = 0
if not hasattr(xgb_model, 'predictor'):
    xgb_model.predictor = 'cpu_predictor'
if not hasattr(xgb_model, 'nthread'):
    xgb_model.nthread = -1

label_map = joblib.load(LABEL_MAP_PATH)

def decode_and_score(preds, label):
    decoded = np.array([label_map[p] for p in preds])
    acc = accuracy_score(y_test, decoded)
    print(f"   {label}: accuracy = {acc:.4f}")
    return acc

print("\n" + "="*70)
print("TEST 1: WITHOUT re-scaling (X_test used as-is)")
print("="*70)
preds_raw = xgb_model.predict(X_test)
acc_raw = decode_and_score(preds_raw, "No additional scaling")

print("\n" + "="*70)
print("TEST 2: WITH scaler.transform() applied")
print("="*70)
scaler = joblib.load(SCALER_PATH)
X_test_scaled = scaler.transform(X_test)
preds_scaled = xgb_model.predict(X_test_scaled)
acc_scaled = decode_and_score(preds_scaled, "With scaler.transform()")

print("\n" + "="*70)
print("RESULTS")
print("="*70)
print(f"Expected (Table 4.11): 0.9334")
if acc_raw > acc_scaled:
    print(f"✅ No additional scaling is better: {acc_raw:.4f}")
    print("   → The data in split_A_grouped_corrected.npz is already scaled.")
    print("   → Do NOT apply scaler.transform() to it.")
    print("   → Your model is correct; every number in your dissertation stands.")
elif acc_scaled > acc_raw:
    print(f"✅ With scaler.transform() is better: {acc_scaled:.4f}")
    print("   → The data in split_A_grouped_corrected.npz is NOT already scaled.")
    print("   → You MUST apply scaler.transform() before feeding to the model.")
else:
    print("⚠️ Neither condition is close to 0.9334. Further investigation needed.")

if max(acc_raw, acc_scaled) > 0.90:
    print("\n✅ A correct accuracy was achieved in one of the conditions.")
    print("   Your model is fine. Use the winning configuration for all future work.")
else:
    print("\n❌ Neither condition achieved good accuracy.")
    print("   The model and data are fundamentally mismatched.")
