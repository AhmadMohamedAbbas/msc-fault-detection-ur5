#!/usr/bin/env python3
# extract_features_combined.py – 144-feature extraction for 30-channel combined dataset
# WITH DOMAIN CORRECTION APPLIED (Week 1 Task 2)
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import scipy.stats as stats
from scipy import signal as spsig
from scipy.signal import find_peaks
import h5py
import pandas as pd
import glob
import os
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# NEW: Import domain correction module
# ------------------------------------------------------------
from apply_domain_correction import correct_effort_channels, get_domain_from_path

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
COMBINED_DIR = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/combined/'
WINDOW_SIZE = 125   # 1 second at 125 Hz
STRIDE = 25         # 0.2 second stride
FS = 125            # sampling frequency (Hz)

# ------------------------------------------------------------
# Safe kurtosis/skew
# ------------------------------------------------------------
def safe_kurtosis(x, threshold=1e-8):
    if x.std() < threshold:
        return 0.0
    return stats.kurtosis(x)

def safe_skew(x, threshold=1e-8):
    if x.std() < threshold:
        return 0.0
    return stats.skew(x)

# ------------------------------------------------------------
# 144-feature extraction (no IMU, no F/T)
# ------------------------------------------------------------
def extract_features_144(win_js, win_te, win_ee):
    """
    Extract 144 features from one 30-channel window.
    win_js: (125, 19) -- joint states (time + 18ch)
    win_te: (125, 6)  -- tracking error (6ch, NOVEL)
    win_ee: (125, 7)  -- ee_pose (time + 6ch, Dr Das)
    Returns: dict of 144 feature_name -> value
    """
    feats = {}
    FS = 125

    # === FAMILY 1: Time-domain joint states (72 features) ===
    ch_groups = {'pos': range(1, 7), 'vel': range(7, 13), 'eff': range(13, 19)}
    for ch_name, col_range in ch_groups.items():
        for j, col in enumerate(col_range):
            x = win_js[:, col]
            feats[f'j{j}_{ch_name}_rms']  = np.sqrt(np.mean(x**2))
            feats[f'j{j}_{ch_name}_kurt'] = safe_kurtosis(x)
            feats[f'j{j}_{ch_name}_std']  = x.std()
            feats[f'j{j}_{ch_name}_skew'] = safe_skew(x)

    # === FAMILY 2: Frequency-domain effort (24 features) ===
    for j in range(6):
        x = win_js[:, j + 13]
        f_ax, psd = spsig.welch(x, fs=FS, nperseg=min(64, len(x)))
        psd_n = psd / (psd.sum() + 1e-12)
        feats[f'j{j}_eff_spec_ent']   = -(psd_n * np.log(psd_n + 1e-12)).sum()
        feats[f'j{j}_eff_band_low']  = psd[f_ax < 2].sum()
        feats[f'j{j}_eff_band_mid']  = psd[(f_ax >= 2) & (f_ax < 5)].sum()
        feats[f'j{j}_eff_band_high'] = psd[f_ax >= 5].sum()

    # === FAMILY 3: Tracking error (24 + 6 cross-joint = 30 features, NOVEL) ===
    for j in range(6):
        te = win_te[:, j]
        feats[f'te_j{j}_rms']     = np.sqrt(np.mean(te**2))
        feats[f'te_j{j}_std']     = te.std()
        feats[f'te_j{j}_max_abs'] = np.abs(te).max()
        feats[f'te_j{j}_kurt']    = safe_kurtosis(te)

    # Cross-joint ratio
    te_all = win_te
    for j in range(6):
        te_others_std = np.delete(te_all, j, axis=1).std(axis=1).mean()
        feats[f'te_j{j}_vs_others_ratio'] = te_all[:, j].std() / (te_others_std + 1e-8)

    # === FAMILY 4: IMU and F/T are EXCLUDED from combined dataset ===
    # No features from this family.

    # === FAMILY 5: ee_pose (18 features, Dr Das) ===
    for ch_n, col in [('x', 1), ('y', 2), ('z', 3),
                      ('roll', 4), ('pitch', 5), ('yaw', 6)]:
        x = win_ee[:, col]
        feats[f'ee_{ch_n}_mean']  = x.mean()
        feats[f'ee_{ch_n}_std']   = x.std()
        feats[f'ee_{ch_n}_range'] = x.max() - x.min()

    # Total: 72 + 24 + 30 + 18 = 144 features
    return feats

# ------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------
fault_map = {'none': 0, 'payload': 1, 'friction': 2, 'contact': 3, 'drift': 4}

# Find all combined files
files = sorted(glob.glob(os.path.join(COMBINED_DIR, 'combined_*.h5')))
print(f"Total combined files found: {len(files)}")  # Should be ~2009

all_features = []
source_files = []          

for file_idx, fp in enumerate(files):
    if file_idx % 100 == 0:
        print(f"Processing file {file_idx+1}/{len(files)}")
    
    with h5py.File(fp, 'r') as f:
        # --- NEW: Load raw joint_states array ---
        js_raw = f['joint_states'][:]   # (N, 19) includes time + 18 channels
        
        # --- NEW: Apply domain correction to effort channels ---
        domain = get_domain_from_path(fp)   # 'simulation_downsampled' or 'real_ur5_rtde'
        js_corrected = correct_effort_channels(js_raw, domain)   # <-- THE FIX!
        # ---------------------------------------------------------
        
        # Now use the corrected array
        js = js_corrected   # (N, 19) with corrected effort columns
        
        te = f['tracking_error'][:]   # (N, 6)
        ee = f['ee_pose'][:]          # (N, 7)
        
        fault_type = str(f.attrs.get('fault_type', 'none'))
        severity   = str(f.attrs.get('severity',   'none'))
        source     = str(f.attrs.get('data_source', 'unknown'))

    n = min(js.shape[0], te.shape[0], ee.shape[0])

    for start in range(0, n - WINDOW_SIZE, STRIDE):
        end = start + WINDOW_SIZE
        feats = extract_features_144(js[start:end], te[start:end], ee[start:end])
        feats['label']      = fault_map[fault_type]
        feats['fault_type'] = fault_type
        feats['severity']   = severity
        feats['source']     = source
        all_features.append(feats)
        source_files.append(fp)

# ------------------------------------------------------------
# Save feature matrix with provenance
# ------------------------------------------------------------
df = pd.DataFrame(all_features)
df['source_file'] = source_files          
assert len(df) == len(source_files), "Row count mismatch!"

# --- NEW: Changed output path to avoid overwriting original ---
out_path = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/combined/features/combined_feature_matrix_144_corrected.parquet'
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_parquet(out_path, index=False)
print(f"Saved with provenance to {out_path}")

print(f"\nFeature matrix shape: {df.shape}")
print(f"Features per window:   {len([c for c in df.columns if c not in ['label','fault_type','severity','source', 'source_file']])}")
print(f"  Expected: 144")
print("\nBy source and fault type:")
print(df.groupby(['source', 'fault_type'])['label'].count().to_string())

# ------------------------------------------------------------
# Save scaler
# ------------------------------------------------------------
feat_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
scaler = StandardScaler().fit(df[feat_cols].values)
os.makedirs('/home/ahmad/Projects/msc-fault-detection-ur5/04_models', exist_ok=True)
joblib.dump(scaler, '/home/ahmad/Projects/msc-fault-detection-ur5/04_models/scaler_144_corrected.pkl')
print("\nScaler saved to 04_models/scaler_144_corrected.pkl")
