#!/usr/bin/env python3
# regenerate_tsne.py
# Regenerate t-SNE plot from the corrected 144-feature combined dataset.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# ------------------------------------------------------------------
# 1. LOAD YOUR ACTUAL 144-FEATURE COMBINED DATASET
# ------------------------------------------------------------------
print("="*70)
print("REGENERATING t-SNE PLOT")
print("="*70)

# Adjust this path to where your 144-feature parquet file is stored
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print(f"\n[1] Loading features from: {FEATURES_PATH}")
df = pd.read_parquet(FEATURES_PATH)

# Identify feature columns (exclude metadata)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
print(f"   Total features: {len(feature_cols)}")
assert len(feature_cols) == 144, f"Expected 144 features, got {len(feature_cols)}"

# Check source names (they should be 'simulation_downsampled' and 'real_ur5_rtde')
print(f"   Sources: {df['source'].unique()}")

# Rename for t-SNE consistency
df['source_label'] = df['source'].map({
    'simulation_downsampled': 'simulation',
    'real_ur5_rtde': 'real_ur5_rtde'
})

# ------------------------------------------------------------------
# 2. BALANCED SAMPLING
# ------------------------------------------------------------------
print("\n[2] Balanced sampling (up to 1000 per class)...")

samples = []
for cls in df["fault_type"].unique():
    cls_df = df[df["fault_type"] == cls]
    n = min(1000, len(cls_df))
    samples.append(cls_df.sample(n=n, random_state=42))
sample_df = pd.concat(samples, ignore_index=True)

print("\n   Sample counts by class and source:")
print(sample_df.groupby(["fault_type", "source_label"]).size())

# ------------------------------------------------------------------
# 3. STANDARDIZE FEATURES
# ------------------------------------------------------------------
print("\n[3] Standardizing features...")
X = StandardScaler().fit_transform(sample_df[feature_cols])
print(f"   Standardized matrix shape: {X.shape}")

# ------------------------------------------------------------------
# 4. t-SNE
# ------------------------------------------------------------------
print("\n[4] Running t-SNE (this may take a minute)...")
tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca")
X_embedded = tsne.fit_transform(X)
sample_df["tsne_x"], sample_df["tsne_y"] = X_embedded[:, 0], X_embedded[:, 1]
print("   t-SNE complete!")

# ------------------------------------------------------------------
# 5. PLOT
# ------------------------------------------------------------------
print("\n[5] Generating figure...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left panel: Colour by fault class
for cls, grp in sample_df.groupby("fault_type"):
    axes[0].scatter(grp["tsne_x"], grp["tsne_y"], s=8, alpha=0.6, label=cls)
axes[0].set_title("Colour by Fault Class (144 features, 30 channels, 125 Hz)")
axes[0].legend(markerscale=2, fontsize=8)
axes[0].grid(True, alpha=0.3)

# Right panel: Colour by data source
colors = {"simulation": "tab:blue", "real_ur5_rtde": "tab:red"}
for src, grp in sample_df.groupby("source_label"):
    axes[1].scatter(grp["tsne_x"], grp["tsne_y"], s=8, alpha=0.6,
                     c=colors.get(src, "gray"), label=src)
axes[1].set_title("Colour by Data Source")
axes[1].legend(markerscale=2, fontsize=8)
axes[1].grid(True, alpha=0.3)

plt.suptitle("Combined Dataset t-SNE (144 features, 30 channels, 125 Hz)")
plt.tight_layout()

# Save
output_path = os.path.join(PROJECT_ROOT, "05_results/fig_tsne_combined_144_corrected.png")
plt.savefig(output_path, dpi=200)
print(f"   ✅ Figure saved to {output_path}")

# Also save the embedded data for later use
sample_df[['tsne_x', 'tsne_y', 'fault_type', 'source_label']].to_csv(
    os.path.join(PROJECT_ROOT, "05_results/tsne_embedded_data.csv"), index=False
)
print("   ✅ Embedded data saved to 05_results/tsne_embedded_data.csv")

print("\n" + "="*70)
print("✅ t-SNE REGENERATION COMPLETE")
print("="*70)
print("\nNote: Check the right-hand panel carefully.")
print("  - If sim and real overlap → good cross-domain transfer")
print("  - If they are separated → domain gap exists (report honestly)")
