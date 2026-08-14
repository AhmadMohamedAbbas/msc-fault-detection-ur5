#!/usr/bin/env python3
# verify_combined_dataset.py – Full combined dataset verification
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import h5py
import pandas as pd
import numpy as np
import glob
import os

# ------------------------------------------------------------
# 1. Locate all combined files (directly in combined/ folder)
# ------------------------------------------------------------
combined_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/combined/'
all_files = sorted(glob.glob(os.path.join(combined_dir, 'combined_*.h5')))

print(f"Total combined files found: {len(all_files)}")

if len(all_files) == 0:
    print("ERROR: No combined files found. Run data_combiner.py first.")
    exit(1)

# ------------------------------------------------------------
# 2. Load and analyse each file
# ------------------------------------------------------------
records = []
for fp in all_files:
    with h5py.File(fp, 'r') as f:
        source = str(f.attrs.get('data_source', 'unknown'))
        fault_type = str(f.attrs.get('fault_type', 'none'))
        severity = str(f.attrs.get('severity', 'none'))
        n_samples = f['joint_states'].shape[0]
        # Check required datasets (ft_sensor and imu may be missing)
        has_js = 'joint_states' in f
        has_te = 'tracking_error' in f
        has_ee = 'ee_pose' in f
        has_ft = 'ft_sensor' in f  # should be False
        has_imu = 'imu' in f        # should be False
        te = f['tracking_error'][:]
        te_rms = np.sqrt(np.mean(te**2, axis=0)).max() * 1000
        
        records.append({
            'source': source,
            'fault_type': fault_type,
            'severity': severity,
            'n_samples': n_samples,
            'has_joint_states': has_js,
            'has_tracking_error': has_te,
            'has_ee_pose': has_ee,
            'has_ft_sensor': has_ft,   # should be False
            'has_imu': has_imu,         # should be False
            'te_rms_max': te_rms,
            'filename': os.path.basename(fp),
        })

df = pd.DataFrame(records)

# ------------------------------------------------------------
# 3. Print summary
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print("\nFile counts by source and fault type:")
print(df.groupby(['source', 'fault_type'])['n_samples'].count().to_string())

print("\nFile counts by severity (for fault types):")
fault_df = df[df.fault_type != 'none']
if len(fault_df) > 0:
    print(fault_df.groupby(['fault_type', 'severity'])['n_samples'].count().to_string())

print("\nQuality checks:")
print(f"  Files missing joint_states:    {(~df.has_joint_states).sum()}")
print(f"  Files missing tracking_error:  {(~df.has_tracking_error).sum()}")
print(f"  Files missing ee_pose:         {(~df.has_ee_pose).sum()}")
print(f"  Files with ft_sensor (should 0): {(df.has_ft_sensor).sum()}")
print(f"  Files with imu (should 0):      {(df.has_imu).sum()}")
print(f"  Files with < 800 samples:      {(df.n_samples < 800).sum()}")
print(f"  Files with te_rms > 500 mrad:   {(df.te_rms_max > 500).sum()}")

# ------------------------------------------------------------
# 4. Expected counts
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("EXPECTED COUNTS")
print("=" * 60)

print("\nExpected simulation counts (source='simulation_downsampled'):")
sim_expected = {
    'none': 540,
    'payload': 201,
    'friction': 201,
    'contact': 201,
    'drift': 201,
}
for ft, count in sim_expected.items():
    print(f"  {ft}: {count}")

print("\nExpected real counts (source='real_ur5_rtde'):")
real_expected = {
    'none': 330,      # 6 conditions × 55 cycles
    'drift': 201,     # 3 severities × 67 cycles
    'payload': 134,    # mild and moderate only (severe if collected)
}
for ft, count in real_expected.items():
    print(f"  {ft}: {count}")

print(f"\nTotal expected files: {sum(sim_expected.values()) + sum(real_expected.values())}")

# ------------------------------------------------------------
# 5. Save report
# ------------------------------------------------------------
df.to_csv('/home/ahmad/Projects/msc-fault-detection-ur5/05_results/combined_dataset_summary.csv', index=False)
print("\nSummary saved to: ../05_results/combined_dataset_summary.csv")
print("\n✅ Verification complete.")
