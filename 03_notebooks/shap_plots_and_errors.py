#!/usr/bin/env python3
# shap_plots_and_errors.py (PATCHED XGBOOST COMPATIBILITY)
# Task 6: Generate Beeswarm and Force plots for XGBoost.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
import shap
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Paths
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/shap_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("[1] Loading data and models...")
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']
y_test_str = split_a['y_test']

df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]

label_map = joblib.load(LABEL_MAP_PATH)
class_names = list(label_map.keys())
y_test_int = np.array([label_map[l] for l in y_test_str])

xgb_model = joblib.load(XGB_MODEL_PATH)

# FIX: Remove stale 'use_label_encoder' attribute from older XGBoost versions
if hasattr(xgb_model, 'use_label_encoder'):
    del xgb_model.use_label_encoder

# Use a subset of 500 samples for SHAP
n_samples = 500
X_subset = X_test[:n_samples]
y_subset = y_test_int[:n_samples]

print("[2] Computing SHAP values...")
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_subset)

# FIX: Handle multiclass SHAP values (list or 3D array)
payload_idx = label_map['payload']

if isinstance(shap_values, list):
    sv_payload = shap_values[payload_idx]
elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    sv_payload = shap_values[:, :, payload_idx]
else:
    sv_payload = shap_values

# ---------------------------------------------------------
# 1. BEESWARM SUMMARY PLOT (For Payload Class)
# ---------------------------------------------------------
print("[3] Generating Beeswarm plot for 'payload' class...")
plt.figure(figsize=(10, 8))
shap.summary_plot(sv_payload, X_subset, feature_names=feature_cols, show=False, class_names=class_names)
plt.title("SHAP Summary: What drives 'payload' predictions?")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_beeswarm_summary_payload.png'), dpi=200, bbox_inches='tight')
plt.close()
print("   ✅ Beeswarm plot saved.")

# ---------------------------------------------------------
# 2. FORCE PLOTS FOR MISCLASSIFIED EXAMPLES
# ---------------------------------------------------------
print("[4] Generating Force plots for misclassified examples...")

# Get XGBoost predictions
xgb_pred = xgb_model.predict(X_subset)
misclassified_indices = np.where(xgb_pred != y_subset)[0]

# Find specifically a misclassified Payload (class 4) or Friction (class 2) example
target_misclass = None
for idx in misclassified_indices:
    if y_subset[idx] in [2, 4]: # 2=friction, 4=payload
        target_misclass = idx
        break

if target_misclass is not None:
    true_label = class_names[y_subset[target_misclass]]
    pred_label = class_names[xgb_pred[target_misclass]]
    
    print(f"   Found misclassified example: True={true_label}, Pred={pred_label}")
    
    # Generate Force Plot for the PREDICTED class (why did it guess wrong?)
    pred_idx = xgb_pred[target_misclass]
    if isinstance(shap_values, list):
        sv_force = shap_values[pred_idx][target_misclass]
    else:
        sv_force = shap_values[target_misclass, :, pred_idx]
        
    base_val = explainer.expected_value[pred_idx] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
    
    # Generate Force Plot
    plt.figure(figsize=(14, 4))
    shap.force_plot(
        base_val, 
        sv_force, 
        X_subset[target_misclass], 
        feature_names=feature_cols,
        matplotlib=True,
        show=False
    )
    plt.title(f"Error Analysis: True={true_label}, Pred={pred_label}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'shap_force_plot_misclassified.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("   ✅ Force plot saved.")
else:
    print("   No payload/friction misclassifications in the first 500 samples.")

print("\n✅ TASK 6 (PLOTS) COMPLETE")
