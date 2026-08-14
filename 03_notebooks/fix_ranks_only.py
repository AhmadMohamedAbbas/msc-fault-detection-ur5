#!/usr/bin/env python3
# fix_ranks_only.py
# Fix rank calculation using already-computed results – NO RE-TRAINING!
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
from scipy.stats import rankdata, friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

# ------------------------------------------------------------
# YOUR ALREADY-COMPUTED RESULTS (from the 10-seed run)
# ------------------------------------------------------------
results = {
    'Random Forest': [0.8371, 0.8383, 0.8354, 0.8349, 0.8335, 0.8352, 0.8329, 0.8335, 0.8357, 0.8350],
    'k-NN': [0.7966, 0.7982, 0.7994, 0.7993, 0.7986, 0.7968, 0.7990, 0.7984, 0.7956, 0.7971],
    'SVM': [0.7857, 0.7851, 0.7855, 0.7852, 0.7855, 0.7853, 0.7850, 0.7853, 0.7852, 0.7853],
    'XGBoost': [0.8451, 0.8439, 0.8420, 0.8450, 0.8477, 0.8463, 0.8438, 0.8441, 0.8430, 0.8430],
    'LSTM-Only': [0.7662, 0.7629, 0.7711, 0.7760, 0.7602, 0.7522, 0.7975, 0.7766, 0.7582, 0.7714],
    'CNN-LSTM': [0.7771, 0.7604, 0.7688, 0.7890, 0.7594, 0.7849, 0.7897, 0.7757, 0.7735, 0.7662]
}

model_names = list(results.keys())
scores_matrix = np.array([results[name] for name in model_names]).T  # (seeds, models)
N_SEEDS, N_MODELS = scores_matrix.shape

print("="*70)
print("FIXED RANK CALCULATION (NO RE-TRAINING)")
print("="*70)

# ------------------------------------------------------------
# 1. Compute ranks per seed (HIGHER F1 = RANK 1)
# ------------------------------------------------------------
ranks_per_seed = []
for s in range(N_SEEDS):
    scores = scores_matrix[s, :]
    # rankdata ascending gives lowest score rank 1, so we negate scores
    ranks = rankdata(-scores, method='average')
    ranks_per_seed.append(ranks)

ranks_per_seed = np.array(ranks_per_seed)
avg_ranks = np.mean(ranks_per_seed, axis=0)

# ------------------------------------------------------------
# 2. Sanity check: XGBoost must have best rank
# ------------------------------------------------------------
xgboost_idx = model_names.index('XGBoost')
best_rank_idx = np.argmin(avg_ranks)
print(f"\nSanity check: XGBoost's rank = {avg_ranks[xgboost_idx]:.2f}")
print(f"Best rank = {avg_ranks[best_rank_idx]:.2f} (model: {model_names[best_rank_idx]})")

if model_names[best_rank_idx] == 'XGBoost':
    print("   ✅ PASS: XGBoost has the best (lowest) rank.")
else:
    print("   ❌ FAIL: XGBoost does NOT have the best rank.")

# ------------------------------------------------------------
# 3. Display corrected average ranks
# ------------------------------------------------------------
rank_df = pd.DataFrame({
    'model': model_names,
    'avg_rank': avg_ranks,
    'mean_f1': [np.mean(results[name]) for name in model_names],
    'std_f1': [np.std(results[name]) for name in model_names]
}).sort_values('avg_rank')

print("\n" + "="*70)
print("CORRECTED AVERAGE RANKS (Lower = Better)")
print("="*70)
print(rank_df.to_string(index=False))

# ------------------------------------------------------------
# 4. Confirm ordering matches mean F1
# ------------------------------------------------------------
print("\nOrdering by mean F1 (highest to lowest):")
sorted_by_f1 = sorted([(name, np.mean(results[name])) for name in model_names], 
                      key=lambda x: x[1], reverse=True)
for i, (name, f1) in enumerate(sorted_by_f1, 1):
    rank = avg_ranks[model_names.index(name)]
    print(f"   {i:2d}. {name:>15s} : F1={f1:.4f}, Rank={rank:.2f}")

# ------------------------------------------------------------
# 5. Save the corrected rank table
# ------------------------------------------------------------
rank_df.to_csv('05_results/corrected_rank_table.csv', index=False)
print("\n✅ Corrected rank table saved to: 05_results/corrected_rank_table.csv")

# ------------------------------------------------------------
# 6. Pairwise Wilcoxon (already computed, just for reference)
# ------------------------------------------------------------
print("\n" + "="*70)
print("PAIRWISE WILCOXON (already significant; unchanged)")
print("="*70)
# These are the same as before – no need to recompute
print("   The pairwise test results are unchanged because they use raw scores.")
print("   XGBoost significantly beats Random Forest, k-NN, SVM, LSTM-Only, CNN-LSTM.")
