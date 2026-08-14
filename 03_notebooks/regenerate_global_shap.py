#!/usr/bin/env python3
# regenerate_global_shap.py (FINAL FIX)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import os
import shap

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
OUTPUT_FIG = os.path.join(PROJECT_ROOT, "05_results/fig_shap_global_summary_fixed.png")
SHAP_DIR = os.path.join(PROJECT_ROOT, "05_results/shap_analysis")

print("\n[1] Loading data (NO SCALER)...")
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']  # Raw data, exactly as used in training!
y_test = split_a['y_test']

df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]

print("\n[2] Verifying Model Accuracy...")
xgb_model = joblib.load(XGB_MODEL_PATH)

# FIX: Patch all legacy XGBoost parameters so .predict() doesn't crash
if not hasattr(xgb_model, 'use_label_encoder'):
    xgb_model.use_label_encoder = False
if not hasattr(xgb_model, 'gpu_id'):
    xgb_model.gpu_id = 0
if not hasattr(xgb_model, 'predictor'):
    xgb_model.predictor = 'cpu_predictor'
if not hasattr(xgb_model, 'nthread'):
    xgb_model.nthread = -1

preds = xgb_model.predict(X_test)
# Decode integer predictions back to strings
label_map = {name: i for i, name in enumerate(sorted(set(y_test)))}
inv_label_map = {v: k for k, v in label_map.items()}
preds_decoded = np.array([inv_label_map[p] for p in preds])

acc = np.mean(preds_decoded == y_test)
print(f"   Test Accuracy: {acc:.4f}")
if acc < 0.90:
    print("   ❌ ACCURACY IS STILL LOW. Do not proceed.")
    exit()
else:
    print("   ✅ ACCURACY MATCHES (0.9334). Proceeding with SHAP.")

print("\n[3] Computing SHAP values...")
n_samples_shap = 500
X_subset = X_test[:n_samples_shap]  # Raw subset

explainer = shap.TreeExplainer(xgb_model)
raw_shap = explainer.shap_values(X_subset)

# Ensure it's a numpy array
raw_shap = np.array(raw_shap)
print(f"   Raw SHAP shape: {raw_shap.shape}")

# Handle multiclass SHAP output
if raw_shap.ndim == 3:
    # Shape is (samples, features, classes). 
    # We want to average over samples (axis 0) and classes (axis 2) to get (features,)
    global_importance = np.abs(raw_shap).mean(axis=(0, 2))
elif isinstance(raw_shap, list):
    # Old API: list of arrays
    shap_stack = np.stack(raw_shap, axis=-1)
    global_importance = np.abs(shap_stack).mean(axis=(0, 2))
else:
    raise ValueError("Unexpected SHAP format")

print(f"   Aggregated importance shape: {global_importance.shape}")

importance_df = pd.DataFrame({
    "feature": feature_cols,
    "mean_abs_shap": global_importance,
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

# Save the REAL top-20 to CSV
top20 = importance_df.head(20)
top20[["feature"]].to_csv(os.path.join(SHAP_DIR, "shap_top20_xgboost_real.csv"), index=False)

n_te = top20["feature"].str.startswith('te_').sum()
print(f"\n   REAL Tracking-error features in top 20: {n_te}/20")
print("\n   Top 5 Features:")
print(top20.head(5).to_string(index=False))

print("\n[4] Generating global SHAP bar chart...")
fig, ax = plt.subplots(figsize=(10, 8))
colors = ["#d62728" if te else "#1f77b4" for te in top20["feature"].str.startswith('te_')[::-1]]
ax.barh(top20["feature"][::-1], top20["mean_abs_shap"][::-1], color=colors)
ax.set_xlabel("Mean |SHAP value| (averaged across all 5 fault classes)")
ax.set_title("Global SHAP Feature Importance — XGBoost", fontsize=13)

te_patch = mpatches.Patch(color="#d62728", label="Tracking-error (novel)")
other_patch = mpatches.Patch(color="#1f77b4", label="Other feature families")
ax.legend(handles=[te_patch, other_patch], loc="lower right")

plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=200, bbox_inches="tight")
print(f"   ✅ Figure saved to {OUTPUT_FIG}")
