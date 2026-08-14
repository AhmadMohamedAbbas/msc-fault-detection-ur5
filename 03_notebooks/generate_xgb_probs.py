#!/usr/bin/env python3
"""
generate_xgb_probs_fixed.py
Generate soft probability labels from XGBoost for Knowledge Distillation.
Uses the already-trained XGBoost model – NO re-fitting needed.
Ahmad Mohamed Abbas – MSc Fault Detection Project 2026
"""

import numpy as np
import pandas as pd
import torch
import joblib
import os
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
# Load the scaler that was used with XGBoost (if available)
SCALER_PATH = os.path.join(PROJECT_ROOT, "04_models/scaler_splitA_corrected.joblib")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/knowledge_distillation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_TRAIN = os.path.join(OUTPUT_DIR, "xgb_train_probs.pt")
OUTPUT_VAL = os.path.join(OUTPUT_DIR, "xgb_val_probs.pt")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("GENERATE XGBOOST TEACHER PROBABILITIES (NO RE-FITTING)")
print("="*70)

split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"✅ Loaded Split A: train={len(split_a['idx_train'])}, val={len(split_a['idx_val'])}")

X_train = split_a['X_train']
X_val = split_a['X_val']

print(f"   Features: {X_train.shape[1]}")

# ------------------------------------------------------------
# 3. LOAD XGBOOST MODEL AND SCALER
# ------------------------------------------------------------
print("\n[1] Loading XGBoost model and scaler...")
xgb_model = joblib.load(XGB_MODEL_PATH)
print(f"   ✅ Model loaded from: {XGB_MODEL_PATH}")

# Try to load the scaler, if not, fit a new one on X_train
try:
    scaler = joblib.load(SCALER_PATH)
    print(f"   ✅ Loaded scaler from: {SCALER_PATH}")
except FileNotFoundError:
    print("   ⚠️ Scaler not found, fitting new scaler on X_train")
    scaler = StandardScaler()
    scaler.fit(X_train)
    print("   ✅ New scaler fitted on X_train")

# ------------------------------------------------------------
# 4. SCALE FEATURES
# ------------------------------------------------------------
print("\n[2] Scaling features...")
X_train_scaled = scaler.transform(X_train)
X_val_scaled = scaler.transform(X_val)
print(f"   Training shape: {X_train_scaled.shape}")
print(f"   Validation shape: {X_val_scaled.shape}")

# ------------------------------------------------------------
# 5. GET XGBOOST PROBABILITIES (NO RE-FITTING)
# ------------------------------------------------------------
print("\n[3] Getting XGBoost probabilities (using loaded model)...")
X_train_probs = xgb_model.predict_proba(X_train_scaled)
X_val_probs = xgb_model.predict_proba(X_val_scaled)

print(f"   Training probabilities shape: {X_train_probs.shape}")
print(f"   Validation probabilities shape: {X_val_probs.shape}")

# Convert to PyTorch tensors
train_probs_tensor = torch.FloatTensor(X_train_probs)
val_probs_tensor = torch.FloatTensor(X_val_probs)

# ------------------------------------------------------------
# 6. SAVE
# ------------------------------------------------------------
print("\n[4] Saving tensors...")
torch.save(train_probs_tensor, OUTPUT_TRAIN)
torch.save(val_probs_tensor, OUTPUT_VAL)
print(f"   ✅ Training probs saved to: {OUTPUT_TRAIN}")
print(f"   ✅ Validation probs saved to: {OUTPUT_VAL}")

# Also save class mapping from the model (if available)
if hasattr(xgb_model, 'classes_'):
    class_names = xgb_model.classes_
    print(f"\n   Class mapping: {dict(zip(range(len(class_names)), class_names))}")

print("\n" + "="*70)
print("✅ XGBOOST TEACHER PROBABILITIES GENERATED")
print("   Ready for Knowledge Distillation training.")
