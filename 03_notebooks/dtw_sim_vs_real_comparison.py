#!/usr/bin/env python3
# dtw_sim_vs_real_comparison.py – DTW similarity between sim and real motion
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import h5py
import numpy as np
import glob
import os
from scipy.interpolate import interp1d
from dtaidistance import dtw

# ------------------------------------------------------------
# 1. Locate files
# ------------------------------------------------------------
sim_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/'
real_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/real/'

sim_files = sorted(glob.glob(os.path.join(sim_dir, 'normal_payload0.0_speed100_trial*.h5')))
real_files = sorted(glob.glob(os.path.join(real_dir, 'real_normal_payload0.0_speed100_trial*.h5')))

if not sim_files:
    print("No simulation normal files found.")
    exit(1)
if not real_files:
    print("No real normal files found.")
    exit(1)

sim_fp = sim_files[0]
real_fp = real_files[0]

print(f"Sim file: {os.path.basename(sim_fp)}")
print(f"Real file: {os.path.basename(real_fp)}")

# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------
with h5py.File(sim_fp, 'r') as f:
    sim_js = f['joint_states'][::4, :]   # downsample to ~125 Hz (500 → 125)

with h5py.File(real_fp, 'r') as f:
    real_js = f['joint_states'][:]

print(f"Sim samples: {len(sim_js)} (after downsampling to 125 Hz)")
print(f"Real samples: {len(real_js)}")

# ------------------------------------------------------------
# 3. Home detection parameters
# ------------------------------------------------------------
HOME_Q = np.array([0.00, -1.57, 0.00, -1.57, 0.00, 0.00])
THRESHOLD = 0.08  # rad – how close to home counts as "at home"

def get_motion_segment(js, joint_col):
    """
    Extract the motion segment from a cycle (trim home dwells at start and end).
    js: joint states array (samples, 19) – includes timestamp in col 0
    joint_col: column index (1-6) for the joint position
    Returns: 1D array of joint positions during motion only.
    """
    # Check if any joint is away from home (motion)
    moving = np.any(np.abs(js[:, 1:7] - HOME_Q) > THRESHOLD, axis=1)
    
    # Find first and last indices where the robot is moving
    motion_indices = np.where(moving)[0]
    if len(motion_indices) == 0:
        print("Warning: No motion detected in file.")
        return js[:, joint_col]
    
    start = motion_indices[0]
    end = motion_indices[-1] + 1  # include last motion sample
    
    return js[start:end, joint_col]

# ------------------------------------------------------------
# 4. DTW analysis per joint
# ------------------------------------------------------------
print("\nDTW distance per joint (lower = more similar):")
print(f"  Joint     DTW distance   Interpretation")
print("  " + "-" * 50)

for j in range(6):
    col = j + 1   # col 0 is timestamp, cols 1-6 are j0-j5 positions
    
    # Extract motion segments (trim home dwells)
    sim_seg = get_motion_segment(sim_js, col)
    real_seg = get_motion_segment(real_js, col)
    
    # Resample both to the same length for fair DTW comparison
    # We use 1000 points (enough to capture shape, not too slow)
    n_points = 1000
    t_norm = np.linspace(0, 1, n_points)
    
    sim_t = np.linspace(0, 1, len(sim_seg))
    real_t = np.linspace(0, 1, len(real_seg))
    
    sim_resampled = interp1d(sim_t, sim_seg, kind='linear', fill_value='extrapolate')(t_norm)
    real_resampled = interp1d(real_t, real_seg, kind='linear', fill_value='extrapolate')(t_norm)
    
    # Compute DTW distance
    dist = dtw.distance(sim_resampled, real_resampled)
    
    # Interpretation: smaller distance = more similar
    if dist < 0.5:
        status = "✅ similar"
    elif dist < 1.0:
        status = "⚠️ moderate difference"
    else:
        status = "❌ different"
    
    print(f"  j{j}_pos    {dist:>10.4f}     {status}")

# ------------------------------------------------------------
# 5. Summary
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("Interpretation:")
print("- DTW distance < 0.5:  excellent shape similarity (kinematic equivalence)")
print("- DTW distance 0.5-1.0: moderate difference – check joint order or timing")
print("- DTW distance > 1.0:  significant difference – investigate waypoints")
print("=" * 60)
