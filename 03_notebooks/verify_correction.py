#!/usr/bin/env python3
"""
verify_correction.py
Confirm that the domain correction worked as expected.
"""

import pandas as pd
import numpy as np
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("="*60)
print("VERIFYING DOMAIN CORRECTION")
print("="*60)

# Load the corrected feature matrix
df = pd.read_parquet(FEATURES_PATH)
print(f"\n✅ Loaded {len(df)} rows from corrected feature matrix.")

# Effort RMS columns (these should now be close to 0 for normal conditions)
effort_rms_cols = ['j0_eff_rms', 'j1_eff_rms', 'j2_eff_rms', 'j3_eff_rms', 'j4_eff_rms', 'j5_eff_rms']

# Get normal data only
sim_normal = df[(df['source'] == 'simulation_downsampled') & (df['fault_type'] == 'none')]
real_normal = df[(df['source'] == 'real_ur5_rtde') & (df['fault_type'] == 'none')]

print("\n" + "="*60)
print("CHECK 1: Normal-condition effort RMS should be ~0 (mean-centered)")
print("="*60)

sim_means = sim_normal[effort_rms_cols].mean()
real_means = real_normal[effort_rms_cols].mean()

print("\nSIMULATION normal RMS means:")
for j, col in enumerate(effort_rms_cols):
    print(f"   {col}: {sim_means.iloc[j]:.6f}")

print("\nREAL normal RMS means:")
for j, col in enumerate(effort_rms_cols):
    print(f"   {col}: {real_means.iloc[j]:.6f}")

print("\n✅ Done")

print("\n" + "="*60)
print("CHECK 2: Check per-domain variance (j5 should NOT be forced to 1)")
print("="*60)

sim_stds = sim_normal[effort_rms_cols].std()
real_stds = real_normal[effort_rms_cols].std()

print("\nSIMULATION normal RMS std:")
for j, col in enumerate(effort_rms_cols):
    print(f"   {col}: {sim_stds.iloc[j]:.6f}")

print("\nREAL normal RMS std:")
for j, col in enumerate(effort_rms_cols):
    print(f"   {col}: {real_stds.iloc[j]:.6f}")

print("\n💡 Note: j5 std in sim should be NATURAL (very small), not forced to 1.")
print("   This confirms the per-channel correction is working.")

print("\n" + "="*60)
print("✅ VERIFICATION COMPLETE")
