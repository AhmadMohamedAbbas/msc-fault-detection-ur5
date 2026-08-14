#!/usr/bin/env python3
# verify_dataset_counts.py
# Pull exact dataset counts for Table 4.3 consistency.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

print("="*70)
print("DATASET COUNT VERIFICATION")
print("="*70)

# ------------------------------------------------------------------
# 1. LOAD THE COMBINED FEATURE MATRIX
# ------------------------------------------------------------------
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("\n[1] Loading combined feature matrix...")
df = pd.read_parquet(FEATURES_PATH)
print(f"   Total rows: {len(df):,}")

# ------------------------------------------------------------------
# 2. COUNT BY SOURCE
# ------------------------------------------------------------------
print("\n[2] Counts by source:")
sim_count = len(df[df['source'] == 'simulation_downsampled'])
real_count = len(df[df['source'] == 'real_ur5_rtde'])
print(f"   Simulation: {sim_count:,}")
print(f"   Real robot: {real_count:,}")
print(f"   Total:      {sim_count + real_count:,}")

# ------------------------------------------------------------------
# 3. COUNT BY FAULT TYPE
# ------------------------------------------------------------------
print("\n[3] Counts by fault type:")
for fault in df['fault_type'].unique():
    count = len(df[df['fault_type'] == fault])
    print(f"   {fault}: {count:,}")

# ------------------------------------------------------------------
# 4. COUNT BY SOURCE + FAULT TYPE
# ------------------------------------------------------------------
print("\n[4] Counts by source and fault type:")
pivot = pd.crosstab(df['source'], df['fault_type'])
print(pivot)

# ------------------------------------------------------------------
# 5. SAVE FOR TABLE 4.3
# ------------------------------------------------------------------
print("\n[5] Saving summary...")

summary = {
    'Total windows': len(df),
    'Simulation windows': sim_count,
    'Real robot windows': real_count,
    'Sources': f"{sim_count:,} / {real_count:,}",
}

summary_df = pd.DataFrame([summary])
summary_path = os.path.join(PROJECT_ROOT, "05_results/dataset_counts_summary.csv")
summary_df.to_csv(summary_path, index=False)
print(f"   ✅ Summary saved to {summary_path}")

print("\n" + "="*70)
print("✅ VERIFICATION COMPLETE")
print("="*70)
