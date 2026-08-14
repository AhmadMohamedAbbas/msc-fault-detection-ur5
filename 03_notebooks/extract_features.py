#!/usr/bin/env python3
# extract_features.py – Sliding window feature extraction (171 features)
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
from scipy import stats as scipy_stats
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
# Configuration
# ------------------------------------------------------------
SIM_DIR = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/'
WINDOW_SIZE = 125   # 1 second at 125 Hz (downsampled)
STRIDE = 25         # 0.2 second stride (80% overlap)
FS = 125            # sampling frequency (Hz)

# ------------------------------------------------------------
# Guard kurtosis/skew against zero variance
# ------------------------------------------------------------

def safe_kurtosis(x, threshold=1e-8):
    """Returns 0.0 instead of NaN when the window has near-zero variance."""
    if x.std() < threshold:
        return 0.0
    return scipy_stats.kurtosis(x)

def safe_skew(x, threshold=1e-8):
    """Returns 0.0 instead of NaN when the window has near-zero variance."""
    if x.std() < threshold:
        return 0.0
    return scipy_stats.skew(x)

# ------------------------------------------------------------
# Feature extraction function (171 features)
# ------------------------------------------------------------
def extract_features(win_js, win_imu, win_ft, win_te, win_ee):
    """
    Extract 171 features from one window.
    win_js:  (WINDOW_SIZE, 19) – joint states (time + 18 channels)
    win_imu: (WINDOW_SIZE, 10) – IMU (time + 9 channels)
    win_ft:  (WINDOW_SIZE, 7)  – F/T sensor (time + 6 channels)
    win_te:  (WINDOW_SIZE, 6)  – tracking error (6 channels, NOVEL)
    win_ee:  (WINDOW_SIZE, 7)  – ee_pose (time + 6 channels, Dr Das)
    Returns: dict of feature_name -> value (171 features total)
    """
    feats = {}

    # === FAMILY 1: Time-domain – joint states (72 features) ===
    ch_groups = {
        'pos': range(1, 7),
        'vel': range(7, 13),
        'eff': range(13, 19),
    }
    for ch_name, col_range in ch_groups.items():
        for j, col in enumerate(col_range):
            x = win_js[:, col]
            feats[f'j{j}_{ch_name}_rms']  = np.sqrt(np.mean(x**2))
            feats[f'j{j}_{ch_name}_kurt'] = safe_kurtosis(x)
            feats[f'j{j}_{ch_name}_std']  = x.std()
            feats[f'j{j}_{ch_name}_skew'] = safe_skew(x)

    # === FAMILY 2: Frequency-domain – effort channels (24 features) ===
    for j in range(6):
        x = win_js[:, j + 13]
        f_ax, psd = spsig.welch(x, fs=FS, nperseg=min(64, len(x)))
        psd_n = psd / (psd.sum() + 1e-12)
        feats[f'j{j}_eff_spec_ent']    = -(psd_n * np.log(psd_n + 1e-12)).sum()
        feats[f'j{j}_eff_band_low']   = psd[f_ax < 2].sum()
        feats[f'j{j}_eff_band_mid']   = psd[(f_ax >= 2) & (f_ax < 5)].sum()
        feats[f'j{j}_eff_band_high']  = psd[f_ax >= 5].sum()

    # === FAMILY 3: Controller-signal – tracking_error (24 + 6 new = 30) ===
    for j in range(6):
        te = win_te[:, j]
        feats[f'te_j{j}_rms']     = np.sqrt(np.mean(te**2))
        feats[f'te_j{j}_std']     = te.std()
        feats[f'te_j{j}_max_abs'] = np.abs(te).max()
        feats[f'te_j{j}_kurt']    = safe_kurtosis(te)

    # NEW: Cross-joint correlation – isolates joint-specific anomalies
    te_all = win_te
    for j in range(6):
        te_others = np.delete(te_all, j, axis=1)
        te_others_std = te_others.std(axis=1).mean()
        feats[f'te_j{j}_vs_others_ratio'] = te_all[:, j].std() / (te_others_std + 1e-8)

    # === FAMILY 4: IMU + F/T sensor (21 + 6 new = 27) ===
    # IMU linear acceleration
    for ax_n, col in [('ax', 8), ('ay', 9), ('az', 10)]:
        x = win_imu[:, col]
        feats[f'imu_{ax_n}_rms']  = np.sqrt(np.mean(x**2))
        feats[f'imu_{ax_n}_std']  = x.std()
        feats[f'imu_{ax_n}_kurt'] = safe_kurtosis(x)

    # F/T sensor (RMS + std)
    for ch_n, col in [('Fx', 1), ('Fy', 2), ('Fz', 3), ('Tx', 4), ('Ty', 5), ('Tz', 6)]:
        x = win_ft[:, col]
        feats[f'ft_{ch_n}_rms'] = np.sqrt(np.mean(x**2))
        feats[f'ft_{ch_n}_std'] = x.std()

    # NEW: F/T impulse peak detection – captures contact impulsiveness
    for ch_n, col in [('Fx', 1), ('Fy', 2), ('Fz', 3)]:
        x = win_ft[:, col]
        peaks, props = find_peaks(np.abs(x), height=2 * x.std())
        feats[f'ft_{ch_n}_n_peaks'] = len(peaks)
        feats[f'ft_{ch_n}_max_peak_height'] = props['peak_heights'].max() if len(peaks) else 0.0

    # === FAMILY 5: ee_pose – end-effector position + orientation (18 features) ===
    for ch_n, col in [('x', 1), ('y', 2), ('z', 3), ('roll', 4), ('pitch', 5), ('yaw', 6)]:
        x = win_ee[:, col]
        feats[f'ee_{ch_n}_mean']  = x.mean()
        feats[f'ee_{ch_n}_std']   = x.std()
        feats[f'ee_{ch_n}_range'] = x.max() - x.min()

    # Total: 72 + 24 + 30 + 27 + 18 = 171 features
    return feats

# ------------------------------------------------------------
# Main pipeline: loop over all HDF5 files
# ------------------------------------------------------------
fault_map = {'none': 0, 'payload': 1, 'friction': 2, 'contact': 3, 'drift': 4}

all_features = []
files = sorted(glob.glob(os.path.join(SIM_DIR, '*.h5')))
print(f"Total HDF5 files found: {len(files)}")   # Expect 1344

for file_idx, fp in enumerate(files):
    if file_idx % 100 == 0:
        print(f"Processing file {file_idx+1}/{len(files)}")
    with h5py.File(fp, 'r') as f:
        js  = f['joint_states'][:]
        imu = f['imu'][:]
        ft  = f['ft_sensor'][:]
        te  = f['tracking_error'][:]
        ee  = f['ee_pose'][:]
        fault_type = str(f.attrs.get('fault_type', 'none'))
        severity   = str(f.attrs.get('severity', 'none'))

    n = min(js.shape[0], imu.shape[0], ft.shape[0], te.shape[0], ee.shape[0])
    label = fault_map[fault_type]

    for start in range(0, n - WINDOW_SIZE, STRIDE):
        end = start + WINDOW_SIZE
        feats = extract_features(
            js[start:end],
            imu[start:end],
            ft[start:end],
            te[start:end],
            ee[start:end]
        )
        feats['label']      = label
        feats['fault_type'] = fault_type
        feats['severity']   = severity
        all_features.append(feats)

# ------------------------------------------------------------
# Save feature matrix as Parquet
# ------------------------------------------------------------
df_feat = pd.DataFrame(all_features)
print(f"Feature matrix shape: {df_feat.shape}")  # (~100,000 rows x 174 cols)

df_feat.to_parquet('02_data/feature_matrix_171.parquet', index=False)
print("Saved feature_matrix_171.parquet")

# ------------------------------------------------------------
# Save scaler for normalisation
# ------------------------------------------------------------
feat_cols = [c for c in df_feat.columns if c not in ['label', 'fault_type', 'severity']]
scaler = StandardScaler().fit(df_feat[feat_cols].values)
os.makedirs('04_models', exist_ok=True)
joblib.dump(scaler, '04_models/scaler_171.pkl')
print("Scaler saved to 04_models/scaler_171.pkl")
