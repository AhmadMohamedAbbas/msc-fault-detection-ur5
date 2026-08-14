#!/usr/bin/env python3
# verify_rf_table_4_10.py
# Compute average ranks for all models to verify Table 4.10.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
from scipy.stats import rankdata
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# ------------------------------------------------------------------
# CONFIGURATION - ADJUST THESE PATHS
# ------------------------------------------------------------------
RESULTS_PATH = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_stabilized_fixed.csv")

# Expected models (in the order you want them in the table)
EXPECTED_MODELS = ["Ensemble", "XGBoost", "Random Forest", "k-NN", "CNN-LSTM", "SVM", "LSTM-Only"]

# ------------------------------------------------------------------
# LOAD AND CHECK
# ------------------------------------------------------------------
print("="*70)
print("VERIFYING TABLE 4.10 (MODEL RANKS)")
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

# Pivot to get models as columns and seeds as rows
pivot_df = df.pivot(index='seed', columns='model', values=f1_col)
print(f"\n[3] Pivoted data shape: {pivot_df.shape}")
print(f"   Models: {list(pivot_df.columns)}")

# Check which expected models are present
available_models = [m for m in EXPECTED_MODELS if m in pivot_df.columns]
missing_models = [m for m in EXPECTED_MODELS if m not in pivot_df.columns]

if missing_models:
    print(f"\n   ⚠️ Missing models: {missing_models}")

if not available_models:
    print("❌ No expected models found in the data!")
    print("   Available models:", list(pivot_df.columns))
    exit(1)

# Use available models for ranking
models_to_use = available_models
print(f"\n   Models to rank: {models_to_use}")

# Compute ranks per seed
rank_matrix = pivot_df[models_to_use].apply(
    lambda row: rankdata(-row), axis=1, result_type="expand"
)
rank_matrix.columns = models_to_use

# Average ranks across seeds
avg_ranks = rank_matrix.mean().sort_values()

print("\n[4] Average ranks (lower = better, 10 seeds):")
print("-" * 40)
for model in models_to_use:
    rank = avg_ranks.get(model, "N/A")
    print(f"   {model:15s}: {rank:.2f}")

# ------------------------------------------------------------------
# COMPARE TO CURRENT TABLE 4.10 (optional)
# ------------------------------------------------------------------
print("\n[5] Comparison with current Table 4.10:")
print("-" * 40)

# Your current Table 4.10 values from the dissertation
current_table = {
    "Ensemble": 1.00,
    "XGBoost": 2.00,
    "k-NN": 3.20,
    "CNN-LSTM": 3.90,
    "SVM": 5.20,
    "LSTM-Only": 5.70,
}

for model in models_to_use:
    current = current_table.get(model, "MISSING")
    computed = avg_ranks.get(model, "N/A")
    if current != "MISSING" and computed != "N/A":
        diff = computed - current
        print(f"   {model:15s}: current={current:.2f}  recomputed={computed:.2f}  diff={diff:+.2f}")
    else:
        print(f"   {model:15s}: current={current}  recomputed={computed}")

# ------------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------------
print("\n[6] Interpretation:")
print("-" * 40)

# Check Random Forest's position
if "Random Forest" in avg_ranks.index:
    rf_rank = avg_ranks["Random Forest"]
    print(f"\n   Random Forest average rank: {rf_rank:.2f}")
    print(f"   Expected position: between XGBoost (2.00) and k-NN (3.20)")
    
    if 2.0 <= rf_rank <= 3.5:
        print("   ✅ Random Forest is correctly positioned.")
    else:
        print("   ⚠️ Random Forest rank is unexpected.")
        print("   This may indicate a data or computation issue.")

print("\n" + "="*70)
print("✅ VERIFICATION COMPLETE")
print("="*70)
