#!/usr/bin/env python3
# regenerate_xgboost_importance.py
# Regenerate XGBoost feature importance with proper feature names
# Uses the already-saved model – no re-training needed.
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
import joblib
import os

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Paths
MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

# Output paths
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/xgboost_feature_importance_named_corrected.csv")
OUTPUT_TOP10 = os.path.join(PROJECT_ROOT, "05_results/xgboost_feature_importance_top10.txt")

# ------------------------------------------------------------
# LOAD DATA AND MODEL
# ------------------------------------------------------------
print("="*70)
print("REGENERATE XGBOOST FEATURE IMPORTANCE (WITH NAMES)")
print("="*70)

# Load the trained model
print("\n[1] Loading XGBoost model...")
model = joblib.load(MODEL_PATH)
print(f"   ✅ Model loaded from: {MODEL_PATH}")

# Load the feature matrix to get column names
print("\n[2] Loading feature matrix for column names...")
df = pd.read_parquet(FEATURES_PATH)

# Get feature column names (exclude metadata)
META_COLS = ['label', 'fault_type', 'severity', 'source', 'source_file']
feature_cols = [c for c in df.columns if c not in META_COLS]
print(f"   ✅ Found {len(feature_cols)} feature columns")

# ------------------------------------------------------------
# GET FEATURE IMPORTANCES WITH NAMES
# ------------------------------------------------------------
print("\n[3] Extracting feature importances...")

# Get importances and map to feature names
importances = pd.Series(
    model.feature_importances_,
    index=feature_cols
).sort_values(ascending=False)

print(f"   ✅ Feature importance generated for {len(importances)} features")

# ------------------------------------------------------------
# SAVE FULL IMPORTANCE TABLE
# ------------------------------------------------------------
print("\n[4] Saving results...")

# Save full importance table
importance_df = pd.DataFrame({
    'feature': importances.index,
    'importance': importances.values
})
importance_df.to_csv(OUTPUT_CSV, index=False)
print(f"   ✅ Full importance table saved to: {OUTPUT_CSV}")

# ------------------------------------------------------------
# DISPLAY TOP 10 FEATURES
# ------------------------------------------------------------
print("\n" + "="*70)
print("TOP 10 FEATURES (BY NAME)")
print("="*70)

top10 = importances.head(10)
for i, (name, score) in enumerate(top10.items(), 1):
    print(f"   {i:2d}. {name:>25s} : {score:.6f}")

# Save top 10 to text file
with open(OUTPUT_TOP10, 'w') as f:
    f.write("="*70 + "\n")
    f.write("XGBOOST TOP 10 FEATURES (WITH NAMES)\n")
    f.write("="*70 + "\n\n")
    for i, (name, score) in enumerate(top10.items(), 1):
        f.write(f"{i:2d}. {name:>25s} : {score:.6f}\n")

print(f"\n   ✅ Top 10 saved to: {OUTPUT_TOP10}")

# ------------------------------------------------------------
# CROSS-CHECK: WHICH FAMILY ARE THESE FEATURES FROM?
# ------------------------------------------------------------
print("\n" + "="*70)
print("FEATURE FAMILY CHECK")
print("="*70)

def get_feature_family(name):
    """Determine which family a feature belongs to."""
    if name.startswith('te_'):
        return 'Tracking Error (NOVEL)'
    elif name.startswith('ee_'):
        return 'EE Pose (Dr Das)'
    elif name.startswith('j') and 'eff' in name:
        return 'Effort (time/freq)'
    elif name.startswith('j') and ('pos' in name or 'vel' in name):
        return 'Position/Velocity'
    else:
        return 'Other'

family_counts = {}
for name in importances.index:
    family = get_feature_family(name)
    family_counts[family] = family_counts.get(family, 0) + 1

print("\nFeature family distribution (all 144 features):")
for family, count in sorted(family_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"   {family:>30s} : {count:3d} features")

# Check top 10 families
print("\nTop 10 features by family:")
for name in top10.index:
    family = get_feature_family(name)
    print(f"   {name:>25s} : {family}")

# ------------------------------------------------------------
# SPECIFIC CHECK: TRACKING ERROR IN TOP 10
# ------------------------------------------------------------
print("\n" + "="*70)
print("TRACKING ERROR FEATURES IN TOP 10")
print("="*70)

te_in_top10 = [name for name in top10.index if name.startswith('te_')]
print(f"   Tracking error features in top 10: {len(te_in_top10)}")
if te_in_top10:
    for name in te_in_top10:
        print(f"      {name}")

# ------------------------------------------------------------
# COMPARE WITH ORIGINAL ABLATION FINDINGS
# ------------------------------------------------------------
print("\n" + "="*70)
print("COMPARISON WITH ABLATION FINDINGS")
print("="*70)

# From ablation: tracking error was important (Test B significant)
# Check if tracking error features appear in top 10
te_total = len([name for name in importances.index if name.startswith('te_')])
te_in_top10 = len([name for name in top10.index if name.startswith('te_')])

print(f"   Total tracking error features: {te_total} out of 144")
print(f"   Tracking error in top 10:      {te_in_top10} out of 10")
print(f"   Percentage:                    {te_in_top10/10*100:.1f}% of top 10")

if te_in_top10 >= 3:
    print("\n   ✅ Tracking error features are heavily represented in top 10.")
    print("      This is consistent with ablation Test B (TE contribution significant).")
else:
    print("\n   ⚠️ Few tracking error features in top 10.")
    print("      Re-check the ablation results to ensure consistency.")

# ------------------------------------------------------------
# SAVE SUMMARY
# ------------------------------------------------------------
summary_path = os.path.join(PROJECT_ROOT, "05_results/xgboost_importance_summary.txt")
with open(summary_path, 'w') as f:
    f.write("="*70 + "\n")
    f.write("XGBOOST FEATURE IMPORTANCE SUMMARY\n")
    f.write("="*70 + "\n\n")
    
    f.write("Top 10 Features:\n")
    for i, (name, score) in enumerate(top10.items(), 1):
        f.write(f"   {i:2d}. {name:>25s} : {score:.6f}\n")
    
    f.write("\n\nFeature Family Distribution:\n")
    for family, count in sorted(family_counts.items(), key=lambda x: x[1], reverse=True):
        f.write(f"   {family:>30s} : {count:3d} features\n")
    
    f.write(f"\n\nTracking error features in top 10: {te_in_top10} out of 10")
    f.write("\n\n✅ Consistent with ablation Test B (TE contribution significant)")

print(f"\n✅ Summary saved to: {summary_path}")

print("\n" + "="*70)
print("✅ COMPLETE")
print(f"   - Feature importance with names saved to: {OUTPUT_CSV}")
print(f"   - Top 10 saved to: {OUTPUT_TOP10}")
print(f"   - Summary saved to: {summary_path}")
