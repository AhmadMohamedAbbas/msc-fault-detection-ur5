#!/usr/bin/env python3
"""
WEEK 1 TASK 1 (FINAL WITH PER-CHANNEL CORRECTION):
Domain-Relative Effort Baseline Computation
Author: Ahmad Mohamed Abbas

Purpose: Computes per-joint mean/std of raw effort for SIM and REAL domains
         using ONLY their respective 'normal' condition files.

KEY IMPROVEMENT: Per-channel correction logic:
    - If BOTH domains have std > 0.01 → full z-score (mean + variance scaling)
    - If EITHER domain has std < 0.01 → mean-centering ONLY (no scaling)
    This avoids both: (a) amplifying noise from near-zero-variance sim signals,
    and (b) erasing genuine signal with an arbitrary floor.
"""

import h5py
import glob
import numpy as np
import json
import os

# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
COMBINED_FOLDER = os.path.join(PROJECT_ROOT, "02_data/combined")
OUTPUT_JSON = os.path.join(COMBINED_FOLDER, "domain_effort_baselines.json")

# ---------------------------------------------------------------------
# 2. EFFORT COLUMN INDICES (CONFIRMED: shape = 19 columns)
# ---------------------------------------------------------------------
EFFORT_COLS = [13, 14, 15, 16, 17, 18]

# ---------------------------------------------------------------------
# 3. DEGENERACY THRESHOLD (from supervisor)
# ---------------------------------------------------------------------
DEGENERATE_THRESHOLD = 0.01   # std below this = near-constant signal

# ---------------------------------------------------------------------
# 4. CORE FUNCTION: Compute baselines from NORMAL data only
# ---------------------------------------------------------------------
def compute_domain_baseline(folder_path, file_pattern, effort_cols):
    """
    Reads all NORMAL HDF5 files matching the pattern,
    extracts raw effort columns, and computes global mean & std.
    """
    full_pattern = os.path.join(folder_path, file_pattern)
    files = glob.glob(full_pattern)
    
    if not files:
        print(f"⚠️ Warning: No files found matching: {full_pattern}")
        return None

    all_effort = []
    print(f"   Processing {len(files)} files...")
    
    for fp in files:
        try:
            with h5py.File(fp, 'r') as f:
                data = f['joint_states'][:]
                effort_data = data[:, effort_cols]
                all_effort.append(effort_data)
        except Exception as e:
            print(f"   Skipping {fp} (Error: {e})")

    if not all_effort:
        return None
        
    all_effort = np.concatenate(all_effort, axis=0)
    
    return {
        'mean': all_effort.mean(axis=0).tolist(),
        'std': all_effort.std(axis=0).tolist(),
        'samples_used': all_effort.shape[0]
    }

# ---------------------------------------------------------------------
# 5. PER-CHANNEL CORRECTION FUNCTION (THE KEY IMPROVEMENT)
# ---------------------------------------------------------------------
def get_correction_strategy(baselines):
    """
    Determines per-channel correction strategy:
    - is_degenerate[i] = True  → mean-centering ONLY (no variance scaling)
    - is_degenerate[i] = False → full z-score (mean + variance scaling)
    """
    sim_std = np.array(baselines['simulation_downsampled']['std'])
    real_std = np.array(baselines['real_ur5_rtde']['std'])
    
    # Degenerate if EITHER domain has near-zero baseline variance
    is_degenerate = (sim_std < DEGENERATE_THRESHOLD) | (real_std < DEGENERATE_THRESHOLD)
    
    print("\n   Per-channel correction strategy:")
    for i in range(6):
        status = "DEGENERATE → mean-centering ONLY" if is_degenerate[i] else "well-behaved → full z-score"
        print(f"      Joint {i} (col {EFFORT_COLS[i]}): {status}")
        print(f"         sim_std={sim_std[i]:.6f}, real_std={real_std[i]:.6f}")
    
    return is_degenerate

def correct_effort_channels(arr, domain, baselines, is_degenerate):
    """
    Applies per-channel correction:
    - Degenerate channels: mean-centering ONLY (no variance scaling)
    - Well-behaved channels: full z-score (mean + variance scaling)
    """
    arr = arr.copy()
    mean = np.array(baselines[domain]['mean'])
    std = np.array(baselines[domain]['std'])
    
    for i, col in enumerate(EFFORT_COLS):
        if is_degenerate[i]:
            # Mean-centering ONLY – no scaling
            arr[:, col] = arr[:, col] - mean[i]
        else:
            # Full z-score
            arr[:, col] = (arr[:, col] - mean[i]) / std[i]
    
    return arr

# ---------------------------------------------------------------------
# 6. MAIN EXECUTION
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("="*60)
    print("WEEK 1 TASK 1: Domain Baseline Calculator")
    print("  (Per-Channel Correction Strategy)")
    print("="*60)
    
    # Step 1: Check the folder
    print(f"\n[1] Looking for files in: {COMBINED_FOLDER}")
    all_files = glob.glob(os.path.join(COMBINED_FOLDER, "*.h5"))
    print(f"   Found {len(all_files)} total HDF5 files.")
    
    if not all_files:
        print("❌ ERROR: No files found! Check your path.")
        exit(1)
    
    # Step 2: Compute SIM baselines
    print("\n[2] Computing SIMULATION baselines from NORMAL files...")
    print("   Pattern: *sim_normal*.h5")
    sim_baseline = compute_domain_baseline(
        COMBINED_FOLDER, 
        "*sim_normal*.h5", 
        EFFORT_COLS
    )
    
    # Step 3: Compute REAL baselines
    print("\n[3] Computing REAL ROBOT baselines from NORMAL files...")
    print("   Pattern: *real_normal*.h5")
    real_baseline = compute_domain_baseline(
        COMBINED_FOLDER, 
        "*real_normal*.h5", 
        EFFORT_COLS
    )
    
    # Package and save
    baselines = {
        'simulation_downsampled': sim_baseline,
        'real_ur5_rtde': real_baseline
    }
    
    os.makedirs(COMBINED_FOLDER, exist_ok=True)
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(baselines, f, indent=2)
    
    print(f"\n✅ Baselines saved to: {OUTPUT_JSON}")
    print(json.dumps(baselines, indent=2, default=str))
    
    # -----------------------------------------------------------------
    # 7. DETERMINE CORRECTION STRATEGY
    # -----------------------------------------------------------------
    if sim_baseline is not None and real_baseline is not None:
        print("\n" + "="*60)
        print("[4] Determining per-channel correction strategy...")
        is_degenerate = get_correction_strategy(baselines)
        
        # Save the strategy alongside the baselines
        with open(OUTPUT_JSON, 'r') as f:
            data = json.load(f)
        data['degenerate_channels'] = is_degenerate.tolist()
        data['degenerate_threshold'] = DEGENERATE_THRESHOLD
        with open(OUTPUT_JSON, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"\n   ✅ Strategy saved to {OUTPUT_JSON}")
        
        # -----------------------------------------------------------------
        # 8. UNIT TEST (with per-channel correction)
        # -----------------------------------------------------------------
        print("\n" + "="*60)
        print("[5] Running Unit Test on a single file...")
        
        test_sim_files = glob.glob(os.path.join(COMBINED_FOLDER, "*sim_normal*.h5"))
        test_real_files = glob.glob(os.path.join(COMBINED_FOLDER, "*real_normal*.h5"))
        
        def test_correction(file_path, domain_key):
            with h5py.File(file_path, 'r') as f:
                raw_data = f['joint_states'][:]
            
            # Apply per-channel correction
            corrected_data = correct_effort_channels(
                raw_data, domain_key, baselines, is_degenerate
            )
            
            corrected_effort = corrected_data[:, EFFORT_COLS]
            print(f"\n   File: {os.path.basename(file_path)}")
            print(f"      Corrected Effort Mean: {corrected_effort.mean(axis=0)}")
            print(f"      Corrected Effort Std:  {corrected_effort.std(axis=0)}")
            print(f"      Expected: Mean ~0 for all; j5 std should be NATURAL (not scaled to 1)")
            return corrected_effort
        
        if test_sim_files:
            print("\n   Testing Simulation Correction:")
            test_correction(test_sim_files[0], 'simulation_downsampled')
        else:
            print("   No sim files to test.")
            
        if test_real_files:
            print("\n   Testing Real Robot Correction:")
            test_correction(test_real_files[0], 'real_ur5_rtde')
        else:
            print("   No real files to test.")
    else:
        print("\n⚠️ Skipping unit test because one or both baselines are missing.")
    
    print("\n" + "="*60)
    print("✅ TASK 1 COMPLETE (PER-CHANNEL CORRECTION)")
    print("   - Degenerate channels: mean-centering ONLY (no variance scaling)")
    print("   - Well-behaved channels: full z-score")
    print("   - Strategy saved in domain_effort_baselines.json")
    print("   - Ready for Task 2 (modifying extraction scripts).")
