#!/usr/bin/env python3
# verify_dataset_balance.py
# Check class imbalance and source splits in the combined dataset.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

print("="*70)
print("DATASET BALANCE VERIFICATION")
print("="*70)

# ------------------------------------------------------------------
# 1. LOAD THE COMBINED FEATURE MATRIX
# ------------------------------------------------------------------
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("\n[1] Loading combined feature matrix...")
df = pd.read_parquet(FEATURES_PATH)
print(f"   Total rows: {len(df):,}")

# ------------------------------------------------------------------
# 2. CLASS IMBALANCE (BY FAULT TYPE)
# ------------------------------------------------------------------
print("\n[2] Class imbalance (by fault type):")
print("   " + "-"*50)
total = len(df)
for fault in df['fault_type'].unique():
    count = len(df[df['fault_type'] == fault])
    pct = (count / total) * 100
    bar = "█" * int(pct / 2)  # Simple bar chart
    print(f"   {fault:>10s}: {count:>8,} ({pct:>5.1f}%) {bar}")

# ------------------------------------------------------------------
# 3. SOURCE SPLIT PER FAULT TYPE
# ------------------------------------------------------------------
print("\n[3] Source split per fault type:")
print("   " + "-"*55)
pivot = pd.crosstab(df['fault_type'], df['source'])
pivot['Total'] = pivot.sum(axis=1)
print(pivot)

# ------------------------------------------------------------------
# 4. DRIFT ANOMALY CHECK
# ------------------------------------------------------------------
print("\n[4] Drift anomaly check:")
drift_sim = len(df[(df['fault_type'] == 'drift') & (df['source'] == 'simulation_downsampled')])
drift_real = len(df[(df['fault_type'] == 'drift') & (df['source'] == 'real_ur5_rtde')])
print(f"   Drift simulation: {drift_sim:,}")
print(f"   Drift real:       {drift_real:,}")
print(f"   Real > Sim?       {'✅ YES' if drift_real > drift_sim else 'NO'}")

# ------------------------------------------------------------------
# 5. ALL OTHER FAULT TYPES (for comparison)
# ------------------------------------------------------------------
print("\n[5] All other fault types (sim vs real):")
for fault in ['payload', 'friction', 'contact']:
    sim = len(df[(df['fault_type'] == fault) & (df['source'] == 'simulation_downsampled')])
    real = len(df[(df['fault_type'] == fault) & (df['source'] == 'real_ur5_rtde')])
    print(f"   {fault}: sim={sim:,}, real={real:,} (sim > real? {'✅' if sim > real else 'NO'})")

# ------------------------------------------------------------------
# 6. PER-CLASS PERCENTAGE BREAKDOWN
# ------------------------------------------------------------------
print("\n[6] Percentage breakdown by fault type:")
for fault in df['fault_type'].unique():
    count = len(df[df['fault_type'] == fault])
    pct = (count / total) * 100
    print(f"   {fault}: {pct:.1f}%")

print("\n" + "="*70)
print("✅ VERIFICATION COMPLETE")
print("="*70)
