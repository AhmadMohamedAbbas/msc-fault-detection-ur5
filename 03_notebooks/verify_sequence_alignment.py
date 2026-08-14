#!/usr/bin/env python3
# verify_sequence_alignment.py – Check row alignment by recomputing j0_pos_rms
import numpy as np
import pandas as pd

seq_data = np.load('02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz')
feat_df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_corrected.parquet')

# The raw sequence channel order:
#   col 0-5:   j0..j5_pos
#   col 6-11:  j0..j5_vel
#   col 12-17: j0..j5_eff (or cur)
#   col 18-23: te_j0..te_j5
#   col 24-29: ee_x, ee_y, ee_z, ee_roll, ee_pitch, ee_yaw
# So j0_pos is column 0 of the raw sequence.

print("Verifying alignment by recomputing j0_pos_rms for 4 rows...")
for i in [0, 500, 50000, len(feat_df) - 1]:
    recomputed = np.sqrt(np.mean(seq_data['X_seq'][i, :, 0] ** 2))
    stored = feat_df.iloc[i]['j0_pos_rms']
    match = np.isclose(recomputed, stored, rtol=1e-3)
    print(f"Row {i:6d}: recomputed={recomputed:.5f}  stored={stored:.5f}  match={match}")
    assert match, f"Row {i} misaligned – STOP, do not train on this sequence data."

print("\nAll spot-checked rows aligned. Safe to proceed with training.")
