# regenerate_anova_from_parquet.py
# Recompute ANOVA on the current 144-feature parquet file.

import numpy as np
import pandas as pd
from scipy import stats
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("="*70)
print("REGENERATING ANOVA (from current parquet)")
print("="*70)

df = pd.read_parquet(FEATURES_PATH)
df_sim = df[df['source'] == 'simulation_downsampled']
print(f"Simulation windows: {len(df_sim)}")

feature_cols = [c for c in df_sim.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
print(f"Features: {len(feature_cols)}")

classes = df_sim["fault_type"].unique()
print(f"Fault classes: {classes}")

results = []
for col in feature_cols:
    groups = [df_sim.loc[df_sim["fault_type"] == c, col].dropna().values for c in classes]
    if all(len(g) > 0 for g in groups):
        f_stat, p_val = stats.f_oneway(*groups)
        results.append({"feature": col, "F": f_stat, "p": p_val})

res_df = pd.DataFrame(results).sort_values("F", ascending=False).reset_index(drop=True)
res_df["rank"] = res_df.index + 1

alpha = 0.05 / len(feature_cols)
res_df["significant"] = res_df["p"] < alpha

# Save
out_path = os.path.join(PROJECT_ROOT, "05_results/anova_current_parquet.csv")
res_df.to_csv(out_path, index=False)
print(f"\n✅ Saved to {out_path}")
print(f"Top 5 features:\n{res_df.head(5)[['rank', 'feature', 'F']].to_string(index=False)}")
