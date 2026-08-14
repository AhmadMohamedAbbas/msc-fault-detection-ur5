#!/usr/bin/env python3
# tsne_anova_combined.py – t-SNE + ANOVA on combined dataset (162 features)
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy import stats as scipy_stats
import os

# ------------------------------------------------------------
# 1. Load combined feature matrix
# ------------------------------------------------------------
df = pd.read_parquet('/home/ahmad/Projects/msc-fault-detection-ur5/02_data/combined_feature_matrix_144.parquet')
feat_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source']]
print(f"Feature matrix: {df.shape}")
print(f"Features per window: {len(feat_cols)}  (expected 162)")

# ------------------------------------------------------------
# 2. t-SNE visualisation (6,000 windows, 1,000 per class, balanced sim/real)
# ------------------------------------------------------------
print("\nSampling 6,000 windows for t-SNE (1,000 per fault class, balanced sim/real)...")
samples = []
for ft in df['fault_type'].unique():
    for src in df['source'].unique():
        sub = df[(df['fault_type'] == ft) & (df['source'] == src)]
        n_sample = min(500, len(sub))
        if n_sample > 0:
            samples.append(sub.sample(n_sample, random_state=42))
df_s = pd.concat(samples, ignore_index=True)

X_scaled = StandardScaler().fit_transform(df_s[feat_cols].values)
y_ft = df_s['fault_type'].values
y_src = df_s['source'].values

print("Running combined t-SNE (162 features, 6,000 points)...")
X_2d = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000).fit_transform(X_scaled)

# ------------------------------------------------------------
# 3. t-SNE plots
# ------------------------------------------------------------
class_styles = {
    'none':     ('Normal',          '#1A6EBF', 'o'),
    'payload':  ('Payload overload', '#1A7A4A', 's'),
    'friction': ('Joint friction',   '#92400E', '^'),
    'contact':  ('Contact fault',    '#991B1B', 'D'),
    'drift':    ('Speed drift',      '#5B21B6', 'P'),
}

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Combined Dataset t-SNE (162 features, 36 channels, 125 Hz)\n'
             'Left: class separation.  Right: sim vs real distribution.', fontsize=13)

# PLOT 1: Colour by fault class
for ft, (label, color, marker) in class_styles.items():
    mask = y_ft == ft
    axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1],
                    c=color, marker=marker, label=label, alpha=0.4, s=10)
axes[0].set_title('t-SNE: Colour by Fault Class\n(sim + real combined, 162 features)', fontsize=11)
axes[0].legend(markerscale=2.5, fontsize=9)
axes[0].grid(True, alpha=0.2)

# PLOT 2: Colour by data source
for src, color, label in [
    ('simulation_downsampled', '#1A6EBF', 'Simulation'),
    ('real_ur5_rtde',          '#991B1B', 'Real UR5e'),
]:
    mask = y_src == src
    axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1],
                    c=color, label=label, alpha=0.4, s=10)
axes[1].set_title('t-SNE: Colour by Data Source\n(sim=blue, real=red -- overlap = good transfer)', fontsize=11)
axes[1].legend(markerscale=2.5, fontsize=9)
axes[1].grid(True, alpha=0.2)

plt.tight_layout()
out_tsne = '/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W7_combined_tsne.png'
plt.savefig(out_tsne, dpi=150)
plt.close()
print(f"Saved: {out_tsne}  (dissertation Figure 4.6)")

# ------------------------------------------------------------
# 4. ANOVA significance test (Bonferroni corrected)
# ------------------------------------------------------------
print("\nRunning ANOVA on 162 features (Bonferroni correction)...")
alpha_corrected = 0.05 / len(feat_cols)
classes = df['fault_type'].unique()
anova_results = []

for feat in feat_cols:
    groups = [df[df.fault_type == cls][feat].dropna().values for cls in classes]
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
df_anova.to_csv('/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W7_anova_combined.csv', index=False)

n_sig = df_anova.significant.sum()
print(f"\nSignificant features: {n_sig}/{len(feat_cols)} ({100 * n_sig / len(feat_cols):.0f}%)")

print("\nTop 20 most discriminative features (by F-statistic):")
print(df_anova.head(20)[['feature', 'family', 'F_stat', 'significant']].to_string(index=False))

print("\nSignificant features by family:")
print(df_anova[df_anova.significant].groupby('family')['feature'].count().to_string())

# ------------------------------------------------------------
# 5. Save summary
# ------------------------------------------------------------
summary_path = '/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W7_anova_combined_summary.txt'
with open(summary_path, 'w') as f:
    f.write(f"ANOVA Summary – Combined Dataset\n")
    f.write(f"===============================\n")
    f.write(f"Total features tested: {len(feat_cols)}\n")
    f.write(f"Significant features (Bonferroni): {n_sig}/{len(feat_cols)} ({100 * n_sig / len(feat_cols):.0f}%)\n")
    f.write(f"Bonferroni threshold: p < {alpha_corrected:.8f}\n\n")
    f.write("Significant features by family:\n")
    f.write(df_anova[df_anova.significant].groupby('family')['feature'].count().to_string())
    f.write("\n\nTop 20 features:\n")
    f.write(df_anova.head(20)[['feature', 'family', 'F_stat']].to_string(index=False))

print(f"\nANOVA summary saved to: {summary_path}")
print("\n✅ Done. t-SNE plot and ANOVA results are ready for your dissertation.")
