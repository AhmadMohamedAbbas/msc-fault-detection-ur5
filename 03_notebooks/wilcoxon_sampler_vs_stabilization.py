import numpy as np
from scipy.stats import wilcoxon

# From your stabilization test:
stabilization_scores = [0.8078, 0.8056, 0.8081, 0.8055, 0.8063]  # test F1 for seed 42,123,456,789,1012
sampler_scores       = [0.8022, 0.8035, 0.8012, 0.8010, 0.8019]   # stabilization+sampler

stat, p = wilcoxon(stabilization_scores, sampler_scores, alternative='greater')
print(f"Wilcoxon test (stabilization > stabil+sampler): W={stat:.1f}, p={p:.4f}")
if p < 0.05:
    print("✅ Significant: stabilization-alone outperforms with sampler")
else:
    print("❌ Not significant (but numeric gap remains)")
