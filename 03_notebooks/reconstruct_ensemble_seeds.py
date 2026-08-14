#!/usr/bin/env python3
# reconstruct_ensemble_seeds.py
# Reconstruct full 7-model Table 4.10 using per-seed Ensemble F1 from the ensemble validation.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import os
from scipy.stats import rankdata, friedmanchisquare

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# --- Paths ---
STATS_PATH = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_stabilized_fixed.csv")
ENSEMBLE_PATH = os.path.join(PROJECT_ROOT, "05_results/ensemble_10seeds_results.csv")

print("="*70)
print("RECONSTRUCT FULL 7-MODEL TABLE 4.10")
print("="*70)

# --- Load main stats ---
df = pd.read_csv(STATS_PATH)
pivot = df.pivot(index='seed', columns='model', values='macro_f1')
print(f"[1] Loaded {len(pivot)} seeds, models: {list(pivot.columns)}")

# --- Load Ensemble per-seed F1 ---
if os.path.exists(ENSEMBLE_PATH):
    ens_df = pd.read_csv(ENSEMBLE_PATH)
    print(f"[2] Ensemble CSV columns: {list(ens_df.columns)}")

    # Find the column containing ensemble F1
    ens_col = None
    for col in ['ensemble_f1', 'f1', 'macro_f1', 'Ensemble']:
        if col in ens_df.columns:
            ens_col = col
            break
    if ens_col is None:
        # If no matching column, try first numeric column
        num_cols = ens_df.select_dtypes(include=['number']).columns
        if len(num_cols) > 0:
            ens_col = num_cols[0]
            print(f"   Using numeric column: '{ens_col}'")
        else:
            print("   ❌ No numeric column found for Ensemble F1.")
            ens_pivot = None
    else:
        print(f"   Using column: '{ens_col}'")

    if ens_col:
        # Check if there's a 'seed' column; if not, use index
        if 'seed' in ens_df.columns:
            ens_pivot = ens_df.set_index('seed')[ens_col]
        else:
            # Assume the DataFrame is indexed by seed already
            ens_pivot = ens_df[ens_col]
        print(f"   Loaded {len(ens_pivot)} Ensemble F1 values")
else:
    print(f"⚠️ Ensemble file not found at {ENSEMBLE_PATH}")
    ens_pivot = None

# --- Merge Ensemble into pivot ---
if ens_pivot is not None:
    # Align seeds
    common_seeds = set(pivot.index) & set(ens_pivot.index)
    if len(common_seeds) == len(pivot):
        pivot['Ensemble'] = ens_pivot.reindex(pivot.index)
        print(f"[3] Added Ensemble column, shape: {pivot.shape}")
    else:
        print(f"⚠️ Seed mismatch: pivot has {len(pivot)}, ensemble has {len(ens_pivot)}")
        # Attempt alignment
        pivot['Ensemble'] = ens_pivot
        pivot = pivot.dropna(subset=['Ensemble'])
        print(f"   After alignment: {len(pivot)} seeds")
else:
    print("⚠️ No Ensemble F1 available. Proceeding with 6 models.")

# --- Define model order ---
all_models = ["Ensemble", "XGBoost", "Random Forest", "k-NN", "CNN-LSTM", "SVM", "LSTM-Only"]
available_models = [m for m in all_models if m in pivot.columns]
print(f"[4] Available models for ranking: {available_models}")

# --- Compute ranks per seed ---
rank_matrix = pivot[available_models].apply(
    lambda row: rankdata(-row), axis=1, result_type="expand"
)
rank_matrix.columns = available_models
avg_ranks = rank_matrix.mean().sort_values()

print("\n[5] Average ranks (10 seeds, 1 = best):")
print("-" * 40)
for model in available_models:
    rank = avg_ranks.get(model, "N/A")
    print(f"   {model:15s}: {rank:.2f}")

# --- Friedman test ---
if len(available_models) >= 2:
    stat, p = friedmanchisquare(*[pivot[m] for m in available_models])
    print(f"\n[6] Friedman test (across {len(available_models)} models): χ²={stat:.2f}, p={p:.4g}")

print("\n" + "="*70)
print("✅ RECONSTRUCTION COMPLETE")
print("="*70)
