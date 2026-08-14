#!/usr/bin/env python3
# tsne_anova.py – t-SNE visualisation + ANOVA significance test
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy import stats as scipy_stats

# ------------------------------------------------------------
# Load feature matrix
# ------------------------------------------------------------
df_feat = pd.read_parquet('/home/ahmad/Projects/msc-fault-detection-ur5/02_data/feature_matrix_171.parquet')
feat_cols = [c for c in df_feat.columns
             if c not in ['label', 'fault_type', 'severity']]
print(f"Feature matrix: {df_feat.shape}")
print(f"Features per window: {len(feat_cols)}")   # Expect 171

# ------------------------------------------------------------
# Handle missing values (NaN)
# ------------------------------------------------------------
print("\nChecking for missing values...")
nan_count = df_feat[feat_cols].isna().any(axis=1).sum()
print(f"Rows with NaN: {nan_count} out of {len(df_feat)}")

if nan_count > 0:
    print("Imputing missing values with column means...")
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(df_feat[feat_cols])
    df_feat[feat_cols] = X_imputed
    print("Missing values imputed.")
else:
    print("No missing values found.")

# ------------------------------------------------------------
# 1. t-SNE visualisation (sampled 5,000 windows)
# ------------------------------------------------------------
print("\nSampling 5,000 windows for t-SNE...")

# Sample 1,000 windows per class
samples = []
for ft in df_feat['fault_type'].unique():
    sub = df_feat[df_feat['fault_type'] == ft]
    n_sample = min(1000, len(sub))
    samples.append(sub.sample(n_sample, random_state=42))
df_s = pd.concat(samples, ignore_index=True)

X_scaled = StandardScaler().fit_transform(df_s[feat_cols].values)
y = df_s['fault_type'].values

print("Running t-SNE on 159 features... (takes 3-5 minutes)")
X_2d = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000).fit_transform(X_scaled)

class_styles = {
    'none':     ('Normal',          '#1A6EBF', 'o'),
    'payload':  ('Payload overload', '#1A7A4A', 's'),
    'friction': ('Joint friction',   '#92400E', '^'),
    'contact':  ('Contact fault',    '#991B1B', 'D'),
    'drift':    ('Speed drift',      '#5B21B6', 'P'),
}

fig, ax = plt.subplots(figsize=(10, 8))
for ft, (label, color, marker) in class_styles.items():
    mask = y == ft
    ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
               c=color, marker=marker, label=label,
               alpha=0.45, s=12, linewidths=0)
ax.set_title('t-SNE Feature Space (159 features, 5 classes)\nNormal + 4 Fault Types', fontsize=13)
ax.legend(markerscale=2.5, fontsize=10)
ax.set_xlabel('t-SNE Dim 1')
ax.set_ylabel('t-SNE Dim 2')
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig('/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W5_tsne_class_separation.png', dpi=150)
plt.close()
print("Saved t-SNE plot: ../05_results/W5_tsne_class_separation.png")

# ------------------------------------------------------------
# 2. ANOVA significance test
# ------------------------------------------------------------
alpha_corrected = 0.05 / len(feat_cols)
print(f"\nBonferroni threshold: p < {alpha_corrected:.8f}")
print(f"Total features tested: {len(feat_cols)}")

classes = df_feat['fault_type'].unique()
anova_results = []

for feat in feat_cols:
    groups = [df_feat[df_feat.fault_type == cls][feat].dropna().values for cls in classes]
    f_stat, p_val = scipy_stats.f_oneway(*groups)
    # Assign family
    if feat.startswith('ee_'):
        family = '5-ee_pose'
    elif feat.startswith('te_'):
        family = '3-tracking_error'
    elif feat.startswith(('imu_', 'ft_')):
        family = '4-IMU_FT'
    elif feat.endswith(('band_low', 'band_mid', 'band_high', 'spec_ent')):
        family = '2-freq'
    else:
        family = '1-time_domain'
    anova_results.append({
        'feature': feat,
        'family': family,
        'F_stat': f_stat,
        'p_value': p_val,
        'significant': p_val < alpha_corrected,
    })

df_anova = pd.DataFrame(anova_results).sort_values('F_stat', ascending=False)
df_anova.to_csv('/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W5_anova_results.csv', index=False)

n_sig = df_anova.significant.sum()
print(f"\nSignificant features: {n_sig}/{len(feat_cols)} ({100 * n_sig / len(feat_cols):.0f}%)")

print("\nTop 20 most discriminative features (by F-statistic):")
print(df_anova.head(20)[['feature', 'family', 'F_stat', 'significant']].to_string(index=False))

print("\nSignificant features by family:")
print(df_anova[df_anova.significant].groupby('family')['feature'].count().to_string())

# ------------------------------------------------------------
# 3. Save summary for Results Section 4.2
# ------------------------------------------------------------
summary_path = '/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W5_anova_summary.txt'
with open(summary_path, 'w') as f:
    f.write(f"ANOVA Summary\n")
    f.write(f"=============\n")
    f.write(f"Total features tested: {len(feat_cols)}\n")
    f.write(f"Significant features (Bonferroni): {n_sig}/{len(feat_cols)} ({100 * n_sig / len(feat_cols):.0f}%)\n")
    f.write(f"Bonferroni threshold: p < {alpha_corrected:.8f}\n\n")
    f.write("Significant features by family:\n")
    f.write(df_anova[df_anova.significant].groupby('family')['feature'].count().to_string())
    f.write("\n\nTop 20 features:\n")
    f.write(df_anova.head(20)[['feature', 'family', 'F_stat']].to_string(index=False))

print(f"\nANOVA summary saved to: ../05_results/W5_anova_summary.txt")
print("\n✅ Done. t-SNE plot and ANOVA results are ready for your dissertation.")
