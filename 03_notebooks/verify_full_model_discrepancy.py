#!/usr/bin/env python3
# verify_full_model_discrepancy.py
# Check if Table 4.9's "Full model" value (0.8131) is plausible
# compared to the 10-seed stabilized CNN-LSTM distribution.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# ------------------------------------------------------------------
# CONFIGURATION - ADJUST THESE PATHS
# ------------------------------------------------------------------
# Path to your 10-seed CNN-LSTM results
RESULTS_PATH = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_stabilized_fixed.csv")

# The value from Table 4.9 "Full model" row
TABLE_4_9_VALUE = 0.8131

# The model to compare against (should be CNN-LSTM)
MODEL_NAME = "CNN-LSTM"

# ------------------------------------------------------------------
# LOAD AND CHECK
# ------------------------------------------------------------------
print("="*70)
print("VERIFYING TABLE 4.9 'FULL MODEL' DISCREPANCY")
print("="*70)

if not os.path.exists(RESULTS_PATH):
    print(f"❌ Results file not found at: {RESULTS_PATH}")
    print("   Please update the path in the script.")
    exit(1)

# Load data
df = pd.read_csv(RESULTS_PATH)
print(f"\n[1] Loaded results from: {RESULTS_PATH}")
print(f"   Columns: {list(df.columns)}")

# Check if 'model' column exists
if 'model' not in df.columns:
    print("❌ No 'model' column found in the CSV.")
    print("   Available columns:", list(df.columns))
    print("   Please check your CSV format.")
    exit(1)

# Check if 'macro_f1' column exists
f1_col = None
for col in ['macro_f1', 'f1', 'Macro F1']:
    if col in df.columns:
        f1_col = col
        break

if f1_col is None:
    print("❌ No F1 column found. Check column names.")
    print("   Available columns:", list(df.columns))
    exit(1)

print(f"\n[2] Using F1 column: '{f1_col}'")

# Filter to the model
model_df = df[df['model'] == MODEL_NAME]
if model_df.empty:
    print(f"❌ No data for model: {MODEL_NAME}")
    print(f"   Available models: {df['model'].unique()}")
    exit(1)

# Get F1 values
f1_values = model_df[f1_col].values

if len(f1_values) != 10:
    print(f"⚠️ Warning: Expected 10 seeds, got {len(f1_values)}")

# Compute statistics
mean_f1 = np.mean(f1_values)
std_f1 = np.std(f1_values)
z_score = (TABLE_4_9_VALUE - mean_f1) / std_f1

print(f"\n[3] {MODEL_NAME} 10-seed results:")
print(f"   Mean F1: {mean_f1:.4f}")
print(f"   Std F1:  {std_f1:.4f}")
print(f"   Values:  {f1_values}")
print(f"\n[4] Table 4.9 'Full model' value: {TABLE_4_9_VALUE:.4f}")
print(f"   Z-score (how many std devs from mean): {z_score:.2f}")
print(f"   Percentile (approx): {100 * (1 - abs(z_score)*0.05):.1f}%")

# Interpretation
if abs(z_score) > 3:
    print("\n⚠️ This is a significant outlier (z > 3).")
    print("   Possible explanations:")
    print("   1. The ablation run used a different training protocol (not stabilized).")
    print("   2. The value is computed on validation/training set, not test set.")
    print("   3. The 10-seed benchmark uses a different data split.")
else:
    print("\n✅ Value is within expected range for this model.")

print("\n" + "="*70)
print("✅ VERIFICATION COMPLETE")
print("="*70)
