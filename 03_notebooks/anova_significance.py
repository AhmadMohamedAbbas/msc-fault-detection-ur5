#!/usr/bin/env python3
# anova_significance.py -- ANOVA F-test per feature, Bonferroni corrected
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import pandas as pd
from scipy.stats import f_oneway

df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144.parquet')
meta_cols = ['label', 'fault_type', 'severity', 'source']
feature_cols = [c for c in df.columns if c not in meta_cols]
classes = df['fault_type'].unique()

results = []
for feat in feature_cols:
    groups = [df.loc[df['fault_type'] == c, feat].values for c in classes]
    f_stat, p_val = f_oneway(*groups)
    results.append({'feature': feat, 'F_statistic': f_stat, 'p_value': p_val})

res_df = pd.DataFrame(results).sort_values('F_statistic', ascending=False)

# Bonferroni-corrected significance threshold:
alpha_corrected = 0.05 / len(feature_cols)
res_df['significant'] = res_df['p_value'] < alpha_corrected

print(f"Bonferroni-corrected alpha: {alpha_corrected:.2e}")
print(f"Significant features: {res_df['significant'].sum()} / {len(feature_cols)}")
print("\nTop 30 features by F-statistic:")
print(res_df.head(30).to_string(index=False))

res_df.to_csv('05_results/anova_144features_bonferroni.csv', index=False)
res_df.head(30)['feature'].to_csv('05_results/top30_features.csv', index=False)
