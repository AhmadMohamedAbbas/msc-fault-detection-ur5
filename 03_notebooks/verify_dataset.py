#!/usr/bin/env python3
"""
Full dataset verification – 1,344 files, all labels, all datasets.
Checks:
- Total file count
- Counts per fault_type + severity
- Presence of all 5 datasets
- NaN count
- ee_pose not all zero
- Sample count > 500
"""

import h5py
import pandas as pd
import glob
import os
import numpy as np

sim_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/'
files = sorted(glob.glob(os.path.join(sim_dir, '*.h5')))
print(f"Total HDF5 files found: {len(files)}")   # Expected: 1344

records = []
for fp in files:
    with h5py.File(fp, 'r') as f:
        # Check presence of all 5 datasets
        has_all = all(d in f for d in [
            'joint_states', 'imu', 'ft_sensor', 'tracking_error', 'ee_pose'
        ])
        # ee_pose: check if it's not all zeros
        ee = f['ee_pose'][:] if 'ee_pose' in f else np.zeros((1, 7))
        ee_z_ok = ee[:, 3].std() > 0.01   # Z column (index 3) should vary
        # NaN count
        nan_count = 0
        for key in f.keys():
            nan_count += np.isnan(f[key][:]).sum()

        records.append({
            'fault_type': str(f.attrs.get('fault_type', 'none')),
            'severity':   str(f.attrs.get('severity', 'none')),
            'has_all_5':  has_all,
            'n_samples':  f['joint_states'].shape[0],
            'nan_count':  nan_count,
            'ee_z_ok':    ee_z_ok,
        })

df = pd.DataFrame(records)

print("\n=== File counts by fault_type and severity ===")
print(df.groupby(['fault_type', 'severity'])['n_samples'].count().to_string())

print("\n=== Quality summary ===")
print(f"  Files missing any dataset: {(~df.has_all_5).sum()}")
print(f"  Files with NaN values:     {(df.nan_count > 0).sum()}")
print(f"  Files with ee_pose=0:      {(~df.ee_z_ok).sum()}")
print(f"  Files with <500 samples:   {(df.n_samples < 500).sum()}")

print("\nAll 4 checks must show 0. If they do, your dataset is fully verified.")
