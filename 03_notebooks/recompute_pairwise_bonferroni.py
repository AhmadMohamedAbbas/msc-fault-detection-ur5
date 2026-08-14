#!/usr/bin/env python3
# recompute_pairwise_bonferroni.py
# Recompute pairwise Wilcoxon tests with Bonferroni correction
# for the full 7-model family (21 comparisons).
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from itertools import combinations
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Paths
STATS_PATH = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_stabilized_fixed.csv")
ENSEMBLE_PATH = os.path.join(PROJECT_ROOT, "05_results/ensemble_10seeds_results.csv")

print("="*70)
print("RECOMPUTE PAIRWISE BONFERRONI TESTS (7 MODELS, 21 COMPARISONS)")
print("="*70)

# Load main stats
df = pd.read_csv(STATS_PATH)
pivot = df.pivot(index='seed', columns='model', values='macro_f1')

# Load Ensemble per-seed F1
ens_df = pd.read_csv(ENSEMBLE_PATH)
ens_pivot = ens_df.set_index('seed')['ensemble_f1']
pivot['Ensemble'] = ens_pivot.reindex(pivot.index)

# Define all 7 models
all_models = ["Ensemble", "XGBoost", "Random Forest", "k-NN", "CNN-LSTM", "SVM", "LSTM-Only"]
pairs = list(combinations(all_models, 2))
n_comparisons = len(pairs)
alpha_bonferroni = 0.05 / n_comparisons

print(f"\n[1] Total pairwise comparisons: {n_comparisons}")
print(f"    Bonferroni-corrected alpha: {alpha_bonferroni:.6f}")

# Compute pairwise tests
results = []
for m1, m2 in pairs:
    # Get paired scores (aligned by seed)
    scores1 = pivot[m1].values
    scores2 = pivot[m2].values
    
    # Remove any NaN pairs
    mask = ~(np.isnan(scores1) | np.isnan(scores2))
    if mask.sum() < 2:
        continue
    
    s1 = scores1[mask]
    s2 = scores2[mask]
    
    stat, p = wilcoxon(s1, s2, alternative='two-sided')
    p_corr = min(p * n_comparisons, 1.0)
    
    results.append({
        "pair": f"{m1} vs {m2}",
        "diff": np.mean(s1) - np.mean(s2),
        "p_raw": p,
        "p_corr": p_corr,
        "significant": p_corr < 0.05
    })

res_df = pd.DataFrame(results).sort_values("p_corr")

print("\n[2] All pairwise comparisons (sorted by corrected p-value):")
print("-" * 70)
print(res_df.to_string(index=False))

# ------------------------------------------------------------------
# Check specific comparisons from your dissertation
# ------------------------------------------------------------------
print("\n[3] Checking specific comparisons referenced in Section 4.6a:")
print("-" * 70)

# Check XGBoost vs CNN-LSTM
xgb_vs_cnn = res_df[res_df["pair"].str.contains("XGBoost.*CNN-LSTM|CNN-LSTM.*XGBoost")]
if len(xgb_vs_cnn) > 0:
    row = xgb_vs_cnn.iloc[0]
    print(f"\n   XGBoost vs CNN-LSTM:")
    print(f"      diff = {row['diff']:.4f}")
    print(f"      p_corr = {row['p_corr']:.6f}")
    print(f"      Significant? {'✅ YES' if row['significant'] else '❌ NO'}")

# Check CNN-LSTM vs LSTM-Only
cnn_vs_lstm = res_df[res_df["pair"].str.contains("CNN-LSTM.*LSTM-Only|LSTM-Only.*CNN-LSTM")]
if len(cnn_vs_lstm) > 0:
    row = cnn_vs_lstm.iloc[0]
    print(f"\n   CNN-LSTM vs LSTM-Only:")
    print(f"      diff = {row['diff']:.4f}")
    print(f"      p_corr = {row['p_corr']:.6f}")
    print(f"      Significant? {'✅ YES' if row['significant'] else '❌ NO'}")

# ------------------------------------------------------------------
# Summary of significant vs non-significant
# ------------------------------------------------------------------
sig_count = res_df[res_df['significant']].shape[0]
non_sig_count = res_df[~res_df['significant']].shape[0]
print(f"\n[4] Summary:")
print(f"    Significant comparisons: {sig_count}/{n_comparisons}")
print(f"    Non-significant:         {non_sig_count}/{n_comparisons}")

# Save to CSV
res_df.to_csv(os.path.join(PROJECT_ROOT, "05_results/pairwise_bonferroni_7models.csv"), index=False)
print(f"\n✅ Results saved to 05_results/pairwise_bonferroni_7models.csv")

print("\n" + "="*70)
print("✅ PAIRWISE BONFERRONI RECOMPUTATION COMPLETE")
print("="*70)
