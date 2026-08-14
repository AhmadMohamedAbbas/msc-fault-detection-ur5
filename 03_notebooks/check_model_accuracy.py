#!/usr/bin/env python3
# check_model_accuracy.py (FINAL - Robust XGBoost loader)
# Verify XGBoost model accuracy despite version warnings.

import numpy as np
import joblib
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")

print("="*70)
print("XGBoost MODEL ACCURACY SANITY CHECK (ROBUST)")
print("="*70)

# Load data
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']
y_test = split_a['y_test']

scaler = joblib.load(SCALER_PATH)
X_test_scaled = scaler.transform(X_test)

# --- Load and patch the model ---
print("\n[1] Loading XGBoost model...")
xgb_model = joblib.load(XGB_MODEL_PATH)

# ---- PATCH all known missing attributes ----
patch_attrs = {
    'use_label_encoder': False,
    'gpu_id': 0,
    'predictor': 'cpu_predictor',
    'n_jobs': -1,
    'nthread': -1,
    'tree_method': 'auto',
    'verbosity': 0,
}
for key, val in patch_attrs.items():
    if not hasattr(xgb_model, key):
        setattr(xgb_model, key, val)
        print(f"   Patched: {key} = {val}")

# Also try to set the underlying Booster's parameters
try:
    booster = xgb_model.get_booster()
    booster.set_param({'predictor': 'cpu_predictor', 'nthread': -1})
    print("   Booster parameters updated.")
except:
    pass

print("   ✅ Model loaded and patched.")

# ---- Try to predict ----
print("\n[2] Evaluating model...")
try:
    # First attempt: direct predict
    preds = xgb_model.predict(X_test_scaled)
    if np.issubdtype(preds.dtype, np.number):
        # If integers, map to class names
        if hasattr(xgb_model, 'classes_'):
            preds = xgb_model.classes_[preds.astype(int)]
        else:
            # Fallback: use label encoder
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            le.fit(y_test)
            preds = le.inverse_transform(preds.astype(int))
    acc = (preds == y_test).mean()
    print(f"   Direct predict succeeded.")
except Exception as e:
    print(f"   Direct predict failed: {e}")
    print("   Falling back to predict_proba...")
    try:
        proba = xgb_model.predict_proba(X_test_scaled)
        # proba shape: (n_samples, n_classes)
        preds_idx = np.argmax(proba, axis=1)
        if hasattr(xgb_model, 'classes_'):
            preds = xgb_model.classes_[preds_idx]
        else:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            le.fit(y_test)
            preds = le.inverse_transform(preds_idx)
        acc = (preds == y_test).mean()
        print("   predict_proba succeeded.")
    except Exception as e2:
        print(f"   predict_proba failed: {e2}")
        print("   Falling back to Booster + DMatrix...")
        try:
            import xgboost as xgb
            booster = xgb_model.get_booster()
            dtest = xgb.DMatrix(X_test_scaled)
            # For classification, booster.predict returns probabilities for each class
            proba = booster.predict(dtest)  # shape (n_samples, n_classes)
            preds_idx = np.argmax(proba, axis=1)
            if hasattr(xgb_model, 'classes_'):
                preds = xgb_model.classes_[preds_idx]
            else:
                # Use label encoder from data
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                le.fit(y_test)
                preds = le.inverse_transform(preds_idx)
            acc = (preds == y_test).mean()
            print("   Booster + DMatrix succeeded.")
        except Exception as e3:
            print(f"   All prediction methods failed: {e3}")
            acc = None

if acc is not None:
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Expected (Table 4.11): 0.9334")
    print(f"Difference: {abs(acc - 0.9334):.4f}")
    if abs(acc - 0.9334) < 0.01:
        print("✅ Model is trustworthy (accuracy matches expected).")
    else:
        print("⚠️ Model accuracy differs from expected — investigate further.")
else:
    print("❌ Could not compute accuracy.")
