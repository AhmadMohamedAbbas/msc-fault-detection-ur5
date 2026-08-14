#!/usr/bin/env python3
# recompute_anova_final.py
# Recompute Table 4.5 (144-feature simulation-only ANOVA).
# Also computes combined-dataset ANOVA (144 features) for Section 4.3.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
from scipy import stats
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

print("="*70)
print("RECOMPUTING ANOVA (FINAL – 144 FEATURES)")
print("="*70)

# ------------------------------------------------------------------
# 1. LOAD CORRECTED 144-FEATURE DATASET
# ------------------------------------------------------------------
print("\n[1] Loading corrected 144-feature dataset...")

FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

df = pd.read_parquet(FEATURES_PATH)
print(f"   Total rows: {len(df)}")

# Filter to simulation only (Table 4.5 uses simulation-only)
df_sim = df[df['source'] == 'simulation_downsampled']
print(f"   Simulation rows: {len(df_sim)}")

# Identify feature columns (exclude metadata)
feature_cols = [c for c in df_sim.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
print(f"   Features: {len(feature_cols)}")  # Should be 144

# ------------------------------------------------------------------
# 2. ASSIGN FEATURE FAMILIES (4 families only)
# ------------------------------------------------------------------
def get_family(col):
    """Assign feature family based on naming convention."""
    if col.startswith("te_"):
        return "3 - Tracking error (novel)"
    elif col.startswith("ee_"):
        return "5 - End-effector pose"
    elif "_spec_" in col or "_ent" in col or "_freq" in col or "_band" in col:
        return "2 - Frequency-domain"
    else:
        return "1 - Time-domain"

family_map = {c: get_family(c) for c in feature_cols}

print("\n   Feature family distribution:")
for fam in sorted(set(family_map.values())):
    count = sum(1 for v in family_map.values() if v == fam)
    print(f"      {fam}: {count}")

# ------------------------------------------------------------------
# 3. ONE-WAY ANOVA PER FEATURE (SIMULATION ONLY, 144 FEATURES)
# ------------------------------------------------------------------
print("\n[2] Running ANOVA per feature (simulation only, 144 features)...")

classes = df_sim["fault_type"].unique()
print(f"   Fault classes: {classes}")

results = []
for col in feature_cols:
    groups = [df_sim.loc[df_sim["fault_type"] == c, col].dropna().values for c in classes]
    if all(len(g) > 0 for g in groups):
        f_stat, p_val = stats.f_oneway(*groups)
        results.append({"feature": col, "family": family_map[col], "F": f_stat, "p": p_val})

res_df = pd.DataFrame(results).sort_values("F", ascending=False).reset_index(drop=True)
res_df["global_rank"] = res_df.index + 1

alpha_bonferroni = 0.05 / len(feature_cols)
res_df["significant"] = res_df["p"] < alpha_bonferroni

print(f"   Bonferroni alpha: {alpha_bonferroni:.6f}")

# ------------------------------------------------------------------
# 4. PER-FAMILY SUMMARY (Table 4.5 – 144 features)
# ------------------------------------------------------------------
print("\n[3] Per-family summary (Table 4.5 equivalent – 144 features):")

summary = []
families = ["1 - Time-domain", "2 - Frequency-domain", "3 - Tracking error (novel)", "5 - End-effector pose"]
for fam in families:
    grp = res_df[res_df["family"] == fam]
    if len(grp) > 0:
        best = grp.iloc[0]
        summary.append({
            "Family": fam,
            "Features": len(grp),
            "Significant": f"{grp['significant'].sum()} ({grp['significant'].mean():.0%})",
            "Best feature": f"{best['feature']} (rank {best['global_rank']}, F={best['F']:.0f})",
            "Median F": f"{grp['F'].median():.0f}"
        })

summary_df = pd.DataFrame(summary)
print("\n" + summary_df.to_string(index=False))

# ------------------------------------------------------------------
# 5. TOP 20 FEATURES OVERALL
# ------------------------------------------------------------------
print("\n[4] Top 20 features overall:")
top20 = res_df.head(20)[['global_rank', 'feature', 'family', 'F']].copy()
top20['F'] = top20['F'].round(0).astype(int)
print(top20.to_string(index=False))

# ------------------------------------------------------------------
# 6. COMBINED-DATASET ANOVA (144 features, all sources)
# ------------------------------------------------------------------
print("\n[5] Combined-dataset ANOVA (144 features, all sources)...")

df_combined = df
feature_cols_combined = [c for c in df_combined.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]

results_combined = []
for col in feature_cols_combined:
    groups = [df_combined.loc[df_combined["fault_type"] == c, col].dropna().values for c in classes]
    if all(len(g) > 0 for g in groups):
        f_stat, p_val = stats.f_oneway(*groups)
        results_combined.append({"feature": col, "F": f_stat, "p": p_val})

res_df_combined = pd.DataFrame(results_combined).sort_values("F", ascending=False).reset_index(drop=True)
res_df_combined["rank"] = res_df_combined.index + 1

alpha_combined = 0.05 / len(feature_cols_combined)
res_df_combined["significant"] = res_df_combined["p"] < alpha_combined

print(f"   Bonferroni alpha: {alpha_combined:.6f}")
print(f"   Significant features: {res_df_combined['significant'].sum()}/{len(res_df_combined)}")

# Top 10 combined features
print("\n   Top 10 combined features (all sources):")
print(res_df_combined.head(10)[['rank', 'feature', 'F']].to_string(index=False))

# ------------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------------
print("\n[6] Saving results...")

# Save simulation ANOVA
res_df.to_csv(os.path.join(PROJECT_ROOT, "05_results/anova_simulation_144_features_final.csv"), index=False)
summary_df.to_csv(os.path.join(PROJECT_ROOT, "05_results/anova_simulation_summary_final.csv"), index=False)

# Save combined ANOVA
res_df_combined.to_csv(os.path.join(PROJECT_ROOT, "05_results/anova_combined_144_features_final.csv"), index=False)

print("   ✅ Results saved to 05_results/")

print("\n" + "="*70)
print("✅ ANOVA RECOMPUTATION COMPLETE")
print("="*70)
