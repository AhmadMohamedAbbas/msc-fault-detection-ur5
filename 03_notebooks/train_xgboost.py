#!/usr/bin/env python3
# train_xgboost.py -- Train XGBoost on corrected data with grouped split
# Uses the same grouped split as CNN-LSTM for fair comparison.
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# Try to import XGBoost
try:
    import xgboost as xgb
except ImportError:
    print("❌ XGBoost not installed! Run: pip install xgboost")
    exit(1)

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# --- CORRECTED DATA PATHS ---
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")

# Output paths
MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "05_results/xgboost_corrected_results.csv")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("XGBOOST TRAINING (CORRECTED DATA)")
print("="*70)

# Load split
split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"✅ Loaded Split A: train={len(split_a['idx_train'])}, "
      f"val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

# Get features and labels
X_train = split_a['X_train']
y_train = split_a['y_train']
X_val = split_a['X_val']
y_val = split_a['y_val']
X_test = split_a['X_test']
y_test = split_a['y_test']

print(f"   Features: {X_train.shape[1]}")
print(f"   Classes: {sorted(set(y_train))}")

# Class distribution
print("\nClass distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for c, cnt in zip(unique, counts):
    print(f"   {c}: {cnt}")

# ------------------------------------------------------------
# 3. HANDLE CLASS IMBALANCE WITH SMOTE
# ------------------------------------------------------------
print("\n[1] Applying SMOTE for class balance...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print(f"   After SMOTE: {len(X_train_resampled)} samples")

# ------------------------------------------------------------
# 4. TRAIN XGBOOST
# ------------------------------------------------------------
print("\n[2] Training XGBoost...")

# Create label mapping (XGBoost needs numerical labels starting from 0)
label_map = {name: i for i, name in enumerate(sorted(set(y_train)))}
y_train_idx = np.array([label_map[l] for l in y_train_resampled])
y_val_idx = np.array([label_map[l] for l in y_val])
y_test_idx = np.array([label_map[l] for l in y_test])

inv_label_map = {v: k for k, v in label_map.items()}

# XGBoost parameters (from your original plan)
model = xgb.XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    objective='multi:softmax',
    num_class=len(label_map),
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='mlogloss',
    early_stopping_rounds=20,
)

# Train with validation set for early stopping
model.fit(
    X_train_resampled, 
    y_train_idx,
    eval_set=[(X_train_resampled, y_train_idx), (X_val, y_val_idx)],
    verbose=True
)

print("   ✅ Training complete!")

# ------------------------------------------------------------
# 5. EVALUATE ON TEST SET
# ------------------------------------------------------------
print("\n[3] Evaluating on test set...")
y_pred_idx = model.predict(X_test)
y_pred = np.array([inv_label_map[i] for i in y_pred_idx])

macro_f1 = f1_score(y_test, y_pred, average='macro')
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ Results:")
print(f"   Macro F1: {macro_f1:.4f}")
print(f"   Accuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------
# 6. FEATURE IMPORTANCE
# ------------------------------------------------------------
print("\n[4] Feature importance (top 10):")
importance = model.feature_importances_
indices = np.argsort(importance)[::-1][:10]

# We need to know which features these correspond to
# Since we don't have column names in the split file, we can't label them
# But we can save the importance for later analysis
feature_importance_df = pd.DataFrame({
    'feature_idx': range(len(importance)),
    'importance': importance
}).sort_values('importance', ascending=False)

print("\nTop 10 feature indices:")
for i, idx in enumerate(indices):
    print(f"   {i+1}. Feature {idx}: {importance[idx]:.4f}")

# Save feature importance
importance_path = os.path.join(PROJECT_ROOT, "05_results/xgboost_feature_importance_corrected.csv")
feature_importance_df.to_csv(importance_path, index=False)
print(f"✅ Feature importance saved to: {importance_path}")

# ------------------------------------------------------------
# 7. SAVE MODEL AND RESULTS
# ------------------------------------------------------------
print("\n[5] Saving model and results...")
joblib.dump(model, MODEL_OUT_PATH)
print(f"✅ Model saved to: {MODEL_OUT_PATH}")

# Save results
results_df = pd.DataFrame([{
    'model': 'XGBoost',
    'macro_f1': macro_f1,
    'accuracy': acc,
}])
results_df.to_csv(RESULTS_PATH, index=False)
print(f"✅ Results saved to: {RESULTS_PATH}")

print("\n" + "="*70)
print("✅ XGBOOST TRAINING COMPLETE")
