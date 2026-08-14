#!/usr/bin/env python3
# prepare_ml_data.py -- Build Split A (in-domain) and Split B (cross-domain)
# FROM THE CORRECTED FEATURE MATRIX with GROUPED (leakage-safe) splits.
# 
# CHANGES:
# 1. Reads from combined_feature_matrix_144_corrected.parquet
# 2. Uses GroupShuffleSplit by source_file to prevent data leakage
# 3. Outputs _corrected files (split_A_grouped_corrected.npz, etc.)
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# --- CHANGED: Read CORRECTED feature matrix ---
DATA_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
OUT_DIR = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/")
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 1. Load data and identify columns
# ------------------------------------------------------------
df = pd.read_parquet(DATA_PATH)
print("="*70)
print("PREPARING ML DATA (GROUPED SPLIT)")
print("="*70)

# --- CHANGED: Added 'source_file' to metadata columns ---
META_COLS = ['label', 'fault_type', 'severity', 'source', 'source_file']
feature_cols = [c for c in df.columns if c not in META_COLS]
assert len(feature_cols) == 144, f"Expected 144 features, found {len(feature_cols)}"

print(f"Loaded {len(df):,} windows, {len(feature_cols)} features, "
      f"{df['fault_type'].nunique()} classes.")
print("\nClass balance (whole combined dataset):")
print(df['fault_type'].value_counts())
print("\nSource balance:")
print(df['source'].value_counts())

# --- CHANGED: Check that source_file column exists ---
if 'source_file' not in df.columns:
    print("⚠️ WARNING: 'source_file' column not found in corrected parquet!")
    print("   This script requires the 'source_file' column for grouped splitting.")
    print("   Please re-run extract_features_combined.py with provenance enabled.")
    print("   For now, falling back to row index as group (which is not ideal).")
    groups = np.arange(len(df))  # Fallback: each row is its own group
else:
    groups = df['source_file'].values
    print(f"\n✅ Using 'source_file' as group: {len(set(groups))} unique files")

# Convert to numpy arrays
X = df[feature_cols].to_numpy()
y = df['fault_type'].to_numpy()
idx_all = np.arange(len(df))

# ------------------------------------------------------------
# 2. Split A: In-domain with GROUPED split (leakage-safe)
# ------------------------------------------------------------
print("\n" + "="*70)
print("Split A: In-domain (leakage-safe, grouped by source_file)")
print("="*70)

# --- CHANGED: GroupShuffleSplit instead of train_test_split ---
# First split: 70% train, 30% temp (validation + test)
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
idx_train, idx_temp = next(gss1.split(idx_all, y, groups))

# Second split: 50% of temp for validation, 50% for test (so 15% each of total)
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
# IMPORTANT: We need to pass the subset of groups that correspond to idx_temp
idx_val_rel, idx_test_rel = next(gss2.split(idx_temp, y[idx_temp], groups[idx_temp]))
idx_val = idx_temp[idx_val_rel]
idx_test = idx_temp[idx_test_rel]
# -----------------------------------------------------------------

# Create arrays using indices
X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]

print(f"Train: {len(X_train)} windows ({len(X_train)/len(df)*100:.1f}%)")
print(f"Val:   {len(X_val)} windows ({len(X_val)/len(df)*100:.1f}%)")
print(f"Test:  {len(X_test)} windows ({len(X_test)/len(df)*100:.1f}%)")

# Check no file appears in multiple splits
train_files = set(groups[idx_train])
val_files = set(groups[idx_val])
test_files = set(groups[idx_test])
overlap = train_files & val_files | val_files & test_files | train_files & test_files
if len(overlap) == 0:
    print("✅ No file appears in multiple splits (leakage-safe)")
else:
    print(f"⚠️ WARNING: {len(overlap)} files appear in multiple splits!")

# Fit scaler on training set only
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# --- CHANGED: Output filename with _corrected suffix ---
joblib.dump(scaler, os.path.join(OUT_DIR, 'scaler_splitA_corrected.joblib'))
np.savez(os.path.join(OUT_DIR, 'split_A_grouped_corrected.npz'),
         X_train=X_train_s, y_train=y_train,
         X_val=X_val_s, y_val=y_val,
         X_test=X_test_s, y_test=y_test,
         idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)

print(f"\n✅ Split A saved to: {OUT_DIR}split_A_grouped_corrected.npz")

# ------------------------------------------------------------
# 3. Split B: Cross-domain (simulation → real)
# ------------------------------------------------------------
print("\n" + "="*70)
print("Split B: Cross-domain (sim → real)")
print("="*70)

SIM_LABEL, REAL_LABEL = 'simulation_downsampled', 'real_ur5_rtde'
assert set(df['source'].unique()) >= {SIM_LABEL, REAL_LABEL}, (
    f"Source labels don't match. Found: {df['source'].unique()}. "
    f"Expected: {SIM_LABEL} and {REAL_LABEL}."
)

sim_mask = df['source'] == SIM_LABEL
real_mask = df['source'] == REAL_LABEL

X_sim = df.loc[sim_mask, feature_cols].to_numpy()
y_sim = df.loc[sim_mask, 'fault_type'].to_numpy()
X_real = df.loc[real_mask, feature_cols].to_numpy()
y_real = df.loc[real_mask, 'fault_type'].to_numpy()

# Fit scaler on simulation only
scaler_B = StandardScaler().fit(X_sim)
X_sim_s = scaler_B.transform(X_sim)
X_real_s = scaler_B.transform(X_real)

# --- CHANGED: Output filename with _corrected suffix ---
joblib.dump(scaler_B, os.path.join(OUT_DIR, 'scaler_splitB_corrected.joblib'))
np.savez(os.path.join(OUT_DIR, 'split_B_crossdomain_corrected.npz'),
         X_train=X_sim_s, y_train=y_sim,
         X_test=X_real_s, y_test=y_real)

print(f"✅ Split B saved to: {OUT_DIR}split_B_crossdomain_corrected.npz")
print(f"   Simulation (train): {len(X_sim)} windows")
print(f"   Real (test):        {len(X_real)} windows")

# ------------------------------------------------------------
# 4. Summary
# ------------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"""
Files created in {OUT_DIR}:
  1. split_A_grouped_corrected.npz     - In-domain, grouped split (leakage-safe)
  2. split_B_crossdomain_corrected.npz - Cross-domain (sim→real)
  3. scaler_splitA_corrected.joblib    - Scaler for Split A
  4. scaler_splitB_corrected.joblib    - Scaler for Split B

Next steps:
  1. Run verify_sequence_alignment.py to confirm sequence-parquet alignment
  2. Run train_cnn_lstm.py with corrected files
""")
