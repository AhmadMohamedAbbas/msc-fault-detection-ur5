#!/usr/bin/env python3
# coral_wilcoxon_test.py
# Test if CORAL significantly improves CNN-LSTM cross-domain transfer.
# Uses the 5 paired seeds from the cross-domain experiment.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
from scipy.stats import wilcoxon

# Data from the cross-domain transfer run
no_coral_scores = [0.539745, 0.511520, 0.476990, 0.469103, 0.471033]
with_coral_scores = [0.466491, 0.523599, 0.538021, 0.516306, 0.504313]

print("="*70)
print("CORAL EFFECT WILCOXON TEST")
print("="*70)

print("\nPer-seed comparison:")
print(f"Seed  No CORAL   With CORAL  Difference")
print("-"*50)
for i in range(5):
    diff = with_coral_scores[i] - no_coral_scores[i]
    sign = "+" if diff > 0 else ""
    print(f"  {i}    {no_coral_scores[i]:.4f}    {with_coral_scores[i]:.4f}    {sign}{diff:.4f}")

# Wilcoxon signed-rank test (paired, alternative: with_coral > no_coral)
stat, p = wilcoxon(with_coral_scores, no_coral_scores, alternative='greater')

print("\n" + "="*70)
print("WILCOXON TEST RESULTS")
print("="*70)
print(f"W-statistic: {stat:.1f}")
print(f"p-value:     {p:.4f}")
print(f"→ {'SIGNIFICANT' if p < 0.05 else 'NOT SIGNIFICANT'} (p < 0.05)")

# Also check the effect size
mean_diff = np.mean(with_coral_scores) - np.mean(no_coral_scores)
print(f"\nMean improvement: {mean_diff:+.4f}")
print(f"Seeds where CORAL helped: {sum(1 for w, n in zip(with_coral_scores, no_coral_scores) if w > n)}/5")

# Interpretation
print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)

if p < 0.05:
    print("✅ CORAL significantly improves CNN-LSTM cross-domain transfer (p < 0.05).")
    print("   This is a confirmed finding, but note the small sample size (n=5).")
else:
    print("⚠️ CORAL does NOT significantly improve CNN-LSTM cross-domain transfer (p >= 0.05).")
    print("   The effect is suggestive (4/5 seeds improved) but not statistically confirmed.")
    print("   This is a 'promising but unconfirmed' finding worth mentioning with caution.")
