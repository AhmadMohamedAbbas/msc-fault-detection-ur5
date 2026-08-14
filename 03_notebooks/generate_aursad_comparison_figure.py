#!/usr/bin/env python3
# generate_aursad_comparison_figure.py (SINGLE CYCLE FIX)
# Compare joint position trajectories from simulated UR5e and AURSAD UR3e.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import pandas as pd
import h5py

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
OUTPUT_FIG = os.path.join(PROJECT_ROOT, "05_results/fig_joint_trajectory_comparison.png")
AURSAD_PKL_PATH = os.path.join(PROJECT_ROOT, "02_data/aursad/AURSAD.pkl")

# ------------------------------------------------------------
# 2. LOAD SIMULATED UR5e DATA
# ------------------------------------------------------------
def load_sim_ur5e_data():
    sim_folder = os.path.join(PROJECT_ROOT, "02_data/combined")
    sim_files = glob.glob(os.path.join(sim_folder, "combined_sim_normal_*.h5"))
    if not sim_files:
        print("❌ No simulation files found!")
        return None
    
    print(f"   Loading simulation file: {os.path.basename(sim_files[0])}")
    with h5py.File(sim_files[0], 'r') as f:
        js = f['joint_states'][:]
        positions = js[:, 1:7]
        timestamps = js[:, 0]
    
    timestamps = timestamps - timestamps[0]
    return timestamps, positions

# ------------------------------------------------------------
# 3. LOAD AURSAD DATA (SINGLE CYCLE EXTRACTION)
# ------------------------------------------------------------
def load_aursad_pkl(pkl_path):
    if not os.path.exists(pkl_path):
        print(f"   ❌ AURSAD pickle file not found at: {pkl_path}")
        return None
    
    print(f"   Loading AURSAD pickle file: {os.path.basename(pkl_path)}")
    try:
        data = pd.read_pickle(pkl_path)
        
        # If it's a dictionary, try to extract a DataFrame from it
        if isinstance(data, dict):
            for key in ['joint_states', 'data', 'df', 'normal']:
                if key in data and isinstance(data[key], pd.DataFrame):
                    data = data[key]
                    break
        
        if not isinstance(data, pd.DataFrame):
            print("   ❌ Could not extract a Pandas DataFrame from the pickle.")
            return None
            
        print(f"   Total AURSAD rows loaded: {len(data)}")
        
        # FIX 1: Slice only the first 2000 rows (approx 20 seconds at 100Hz)
        # This extracts a single robot cycle so it looks like the simulation plot
        if len(data) > 2000:
            data = data.iloc[:2000].copy()
            print(f"   Sliced to first 2000 rows (single cycle) for visualization.")
        
        # Smart detection of position columns (radians)
        pos_cols = []
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_min = data[col].min()
            col_max = data[col].max()
            if -6.28 <= col_min <= 6.28 and -6.28 <= col_max <= 6.28 and col_max != col_min:
                pos_cols.append(col)
                if len(pos_cols) == 6:
                    break
        
        if len(pos_cols) < 3:
            print("   ⚠️ Could not confidently identify position columns. Using first 6 numeric columns.")
            pos_cols = numeric_cols[:6].tolist()
        else:
            print(f"   ✅ Detected position columns: {pos_cols}")
            
        positions = data[pos_cols].values
        
        # FIX 2: Generate timestamps at 100Hz (AURSAD sampling rate)
        timestamps = np.arange(len(positions)) / 100.0
            
        return timestamps, positions
    
    except Exception as e:
        print(f"   ❌ Error loading pickle: {e}")
        return None

# ------------------------------------------------------------
# 4. MAIN EXECUTION
# ------------------------------------------------------------
print("="*70)
print("GENERATING JOINT TRAJECTORY COMPARISON FIGURE")
print("="*70)

print("\n[1] Loading simulated UR5e data...")
sim_data = load_sim_ur5e_data()
if sim_data is None:
    exit(1)
sim_timestamps, sim_positions = sim_data

print("\n[2] Loading AURSAD UR3e data...")
aursad_data = load_aursad_pkl(AURSAD_PKL_PATH)

if aursad_data is None:
    print("   ❌ Failed to load AURSAD data. Cannot generate figure.")
    exit(1)

aursad_timestamps, aursad_positions = aursad_data

# ------------------------------------------------------------
# 5. PLOT COMPARISON
# ------------------------------------------------------------
print("\n[3] Generating figure...")

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

joint_names = ['Shoulder Pan (j0)', 'Shoulder Lift (j1)', 'Elbow (j2)']
colors = ['#1A6EBF', '#2E86AB', '#A23B72']

# --- Plot 1: Simulated UR5e ---
ax = axes[0]
ax.plot(sim_timestamps, sim_positions[:, 0], label=joint_names[0], color=colors[0], linewidth=1.5)
ax.plot(sim_timestamps, sim_positions[:, 1], label=joint_names[1], color=colors[1], linewidth=1.5)
ax.plot(sim_timestamps, sim_positions[:, 2], label=joint_names[2], color=colors[2], linewidth=1.5)

ax.set_ylabel('Joint Position (rad)', fontsize=11)
ax.set_title('(a) Simulated UR5e (This Work)', fontsize=12)
ax.set_xlim(0, 20)  # Force x-axis to 0-20 seconds
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', fontsize=9)

# --- Plot 2: AURSAD UR3e ---
ax = axes[1]

# FIX 3: Apply heavy smoothing (50-point rolling window) to real sensor noise
pos_aursad_df = pd.DataFrame(aursad_positions)
pos_aursad_smoothed = pos_aursad_df.rolling(window=50, min_periods=1, center=True).mean().values

ax.plot(aursad_timestamps, pos_aursad_smoothed[:, 0], label=joint_names[0], color=colors[0], linewidth=1.5)
ax.plot(aursad_timestamps, pos_aursad_smoothed[:, 1], label=joint_names[1], color=colors[1], linewidth=1.5)
ax.plot(aursad_timestamps, pos_aursad_smoothed[:, 2], label=joint_names[2], color=colors[2], linewidth=1.5)

ax.set_xlabel('Time (s)', fontsize=11)
ax.set_ylabel('Joint Position (rad)', fontsize=11)
ax.set_title('(b) AURSAD UR3e (Jakub et al., 2021)', fontsize=12)
ax.set_xlim(0, 20)  # Force x-axis to match simulation plot
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', fontsize=9)

plt.suptitle('Joint Position Trajectories: Sim-to-Real Comparison', fontsize=14, y=0.98)
plt.tight_layout()
plt.subplots_adjust(top=0.93)

plt.savefig(OUTPUT_FIG, dpi=200, bbox_inches='tight')
print(f"   ✅ Figure saved to {OUTPUT_FIG}")

print("\n" + "="*70)
print("✅ FIGURE GENERATION COMPLETE")
print("="*70)
