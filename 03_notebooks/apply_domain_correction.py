#!/usr/bin/env python3
"""
apply_domain_correction.py
Single source of truth for domain-relative effort correction.
Used by both extract_features_combined.py and build_sequence_dataset.py.
"""

import json
import numpy as np
import os

# ---------------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
BASELINE_JSON = os.path.join(PROJECT_ROOT, "02_data/combined/domain_effort_baselines.json")
EFFORT_COLS = [13, 14, 15, 16, 17, 18]

# ---------------------------------------------------------------------
# 2. LOAD BASELINES AND DEGENERACY STRATEGY (once at module import)
# ---------------------------------------------------------------------
with open(BASELINE_JSON, 'r') as f:
    BASELINES = json.load(f)

# Extract degeneracy flags from the JSON
# If 'degenerate_channels' exists, use it. Otherwise, compute it.
if 'degenerate_channels' in BASELINES:
    IS_DEGENERATE = np.array(BASELINES['degenerate_channels'], dtype=bool)
else:
    # Fallback: compute from std values
    sim_std = np.array(BASELINES['simulation_downsampled']['std'])
    real_std = np.array(BASELINES['real_ur5_rtde']['std'])
    DEGENERATE_THRESHOLD = 0.01
    IS_DEGENERATE = (sim_std < DEGENERATE_THRESHOLD) | (real_std < DEGENERATE_THRESHOLD)
    print(f"Computed degenerate channels: {IS_DEGENERATE}")

print(f"📊 Correction strategy loaded:")
for i in range(6):
    status = "mean-centering ONLY" if IS_DEGENERATE[i] else "full z-score"
    print(f"   Joint {i}: {status}")

# ---------------------------------------------------------------------
# 3. THE CORRECTION FUNCTION (used by both extraction scripts)
# ---------------------------------------------------------------------
def correct_effort_channels(arr, domain):
    """
    Apply per-channel domain-relative correction to the joint_states array.
    
    Parameters:
    -----------
    arr : np.ndarray, shape (n_samples, 19)
        Raw joint_states array from an HDF5 file.
    domain : str
        Either 'simulation_downsampled' or 'real_ur5_rtde'.
    
    Returns:
    --------
    arr_corrected : np.ndarray, same shape as arr
        Copy of arr with effort columns corrected.
    """
    arr = arr.copy()
    
    # Get baseline stats for this domain
    mean = np.array(BASELINES[domain]['mean'])
    std = np.array(BASELINES[domain]['std'])
    
    # Apply per-channel correction
    for i, col in enumerate(EFFORT_COLS):
        if IS_DEGENERATE[i]:
            # Mean-centering ONLY (no variance scaling)
            arr[:, col] = arr[:, col] - mean[i]
        else:
            # Full z-score (mean + variance scaling)
            arr[:, col] = (arr[:, col] - mean[i]) / std[i]
    
    return arr

# ---------------------------------------------------------------------
# 4. HELPER: Determine domain from file path
# ---------------------------------------------------------------------
def get_domain_from_path(filepath):
    """
    Determine the domain key from a file path.
    """
    if 'sim' in filepath.lower():
        return 'simulation_downsampled'
    elif 'real' in filepath.lower():
        return 'real_ur5_rtde'
    else:
        raise ValueError(f"Could not determine domain from filepath: {filepath}")

# ---------------------------------------------------------------------
# 5. TEST THE MODULE (run this file directly to verify)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("Testing apply_domain_correction.py")
    print("="*60)
    
    # Find one sim and one real file to test
    import glob
    combined_folder = os.path.join(PROJECT_ROOT, "02_data/combined")
    sim_files = glob.glob(os.path.join(combined_folder, "*sim_normal*.h5"))
    real_files = glob.glob(os.path.join(combined_folder, "*real_normal*.h5"))
    
    if sim_files and real_files:
        import h5py
        
        # Test sim
        with h5py.File(sim_files[0], 'r') as f:
            raw = f['joint_states'][:]
        domain = 'simulation_downsampled'
        corrected = correct_effort_channels(raw, domain)
        corrected_effort = corrected[:, EFFORT_COLS]
        print(f"\n✅ SIM test: {os.path.basename(sim_files[0])}")
        print(f"   Corrected effort mean: {corrected_effort.mean(axis=0)}")
        print(f"   Corrected effort std:  {corrected_effort.std(axis=0)}")
        
        # Test real
        with h5py.File(real_files[0], 'r') as f:
            raw = f['joint_states'][:]
        domain = 'real_ur5_rtde'
        corrected = correct_effort_channels(raw, domain)
        corrected_effort = corrected[:, EFFORT_COLS]
        print(f"\n✅ REAL test: {os.path.basename(real_files[0])}")
        print(f"   Corrected effort mean: {corrected_effort.mean(axis=0)}")
        print(f"   Corrected effort std:  {corrected_effort.std(axis=0)}")
        
        print("\n✅ Module test complete!")
    else:
        print("❌ No test files found.")
