#!/usr/bin/env python3
# shap_global_corrected_fixed.py
# Global SHAP plot using RAW features (no scaler), with correct axis aggregation.

import numpy as np
import pandas as pd
import joblib
import os
import shap
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("GLOBAL SHAP (RAW FEATURES, NO SCALER, FIXED AXIS)")
print("="*70)

# Load split
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']
y_test = split_a['y_test']

print(f"X_test shape: {X_test.shape}")

# Load model
model = joblib.load(XGB_MODEL_PATH)
if not hasattr(model, 'use_label_encoder'):
    model.use_label_encoder = False
if not hasattr(model, 'gpu_id'):
    model.gpu_id = 0
if not hasattr(model, 'predictor'):
    model.predictor = 'cpu_predictor'
if not hasattr(model, 'nthread'):
    model.nthread = -1

print("✅ Model loaded and patched.")

# Load feature names
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
print(f"Features: {len(feature_cols)}")

# Use raw X_test, NO scaler
n_samples = 500
X_subset = X_test[:n_samples]

print("\n[1] Computing SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_subset)

if isinstance(shap_values, list):
    shap_stack = np.stack(shap_values, axis=-1)
else:
    shap_stack = shap_values

print(f"   shap_stack shape: {shap_stack.shape}")

# --- FIX: average over samples (axis=0) and classes (axis=2) → features remain ---
mean_abs_shap = np.abs(shap_stack).mean(axis=(0, 2))  # shape (features,)
print(f"   mean_abs_shap shape: {mean_abs_shap.shape}")  # Should be (144,)

# Verify shape matches
assert mean_abs_shap.shape[0] == len(feature_cols), "Shape mismatch!"

# Create importance DataFrame
importance_df = pd.DataFrame({
    'feature': feature_cols,
    'mean_abs_shap': mean_abs_shap
}).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
importance_df['rank'] = importance_df.index + 1
importance_df['is_te'] = importance_df['feature'].str.startswith('te_')

top20 = importance_df.head(20)
n_te = top20['is_te'].sum()

print(f"\nTracking-error features in top 20: {n_te}/20 ({n_te/20*100:.0f}%)")

print("\nTop 20 features:")
for _, row in top20.iterrows():
    te_marker = "✅ TE" if row['is_te'] else "   "
    print(f"   {row['rank']:2d}. {row['feature']:35s} {te_marker}  {row['mean_abs_shap']:.4f}")

# Save CSV
top20[['rank', 'feature']].to_csv(os.path.join(OUTPUT_DIR, "shap_top20_xgboost_corrected_fixed.csv"), index=False)

# Plot
fig, ax = plt.subplots(figsize=(12, 10))
colors = ["#d62728" if te else "#1f77b4" for te in top20["is_te"][::-1]]
ax.barh(top20["feature"][::-1], top20["mean_abs_shap"][::-1], color=colors)
ax.set_xlabel("Mean |SHAP value| (averaged across all 5 fault classes)")
ax.set_title("Global SHAP Feature Importance — XGBoost (All Classes, Raw Features)")
te_patch = mpatches.Patch(color="#d62728", label="Tracking-error (novel)")
other_patch = mpatches.Patch(color="#1f77b4", label="Other feature families")
ax.legend(handles=[te_patch, other_patch], loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_shap_global_corrected_fixed.png"), dpi=200)
print(f"\n✅ Figure saved to {OUTPUT_DIR}/fig_shap_global_corrected_fixed.png")
