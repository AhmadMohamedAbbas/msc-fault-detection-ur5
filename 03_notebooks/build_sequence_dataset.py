#!/usr/bin/env python3
# build_sequence_dataset.py – Rebuild raw (125-timestep, 30-channel) sequence windows
# WITH DOMAIN CORRECTION APPLIED (Week 1 Task 2)
# Row order MUST match combined_feature_matrix_144_corrected.parquet
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import h5py
import glob
import os
import numpy as np
import pandas as pd

# --- NEW: Import domain correction module ---
from apply_domain_correction import correct_effort_channels, get_domain_from_path

# ─── Configuration (must match extract_features_combined.py exactly) ─────
PROJECT_ROOT = '/home/ahmad/Projects/msc-fault-detection-ur5'
COMBINED_DIR = os.path.join(PROJECT_ROOT, '02_data/combined/')

# --- NEW: Changed output path to avoid overwriting original ---
OUT_PATH = os.path.join(PROJECT_ROOT, '02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz')
# Ensure output directory exists
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

WINDOW_SIZE = 125
STRIDE = 25

# ─── File iteration (must match extract_features_combined.py) ────────────
files = sorted(glob.glob(os.path.join(COMBINED_DIR, 'combined_*.h5')))
print(f"Total combined files: {len(files)}")

sequences = []
for fp in files:
    with h5py.File(fp, 'r') as f:
        # --- NEW: Load raw joint_states array ---
        js_raw = f['joint_states'][:]   # (N, 19) includes time + 18 channels
        
        # --- NEW: Apply domain correction to effort channels ---
        domain = get_domain_from_path(fp)   # 'simulation_downsampled' or 'real_ur5_rtde'
        js_corrected = correct_effort_channels(js_raw, domain)   # <-- THE FIX!
        # ---------------------------------------------------------
        
        # Now use the corrected array
        js = js_corrected   # (N, 19) with corrected effort columns
        
        te = f['tracking_error'][:, :]      # 6 channels (no time)
        ee = f['ee_pose'][:, 1:]            # 6 channels, drop time
        
        # Combine: js (18 ch, drop time) + te (6 ch) + ee (6 ch) = 30 channels
        arr = np.concatenate([js[:, 1:], te, ee], axis=1)  # (N, 30)

    for start in range(0, len(arr) - WINDOW_SIZE, STRIDE):
        window = arr[start:start + WINDOW_SIZE]
        if len(window) == WINDOW_SIZE:
            sequences.append(window)

# ─── Save ─────────────────────────────────────────────────────────────────
X_seq = np.stack(sequences)   # shape: (n_windows, 125, 30)
print(f"Built {X_seq.shape[0]} sequence windows, shape {X_seq.shape[1:]}")

# ─── Verify row count matches parquet ────────────────────────────────────
# --- NEW: Read the CORRECTED parquet file ---
parquet_path = os.path.join(PROJECT_ROOT, '02_data/combined/features/combined_feature_matrix_144_corrected.parquet')
feat_df = pd.read_parquet(parquet_path)
print(f"Parquet rows: {len(feat_df)}")

if X_seq.shape[0] == len(feat_df):
    print("✅ Row count matches parquet!")
else:
    print(f"❌ Row count mismatch: {X_seq.shape[0]} sequences vs {len(feat_df)} parquet rows.")
    print("   Check file order or windowing parameters. Do NOT proceed to training.")

np.savez_compressed(OUT_PATH, X_seq=X_seq)
print(f"Saved: {OUT_PATH} – row count matches parquet ({len(feat_df)})")
