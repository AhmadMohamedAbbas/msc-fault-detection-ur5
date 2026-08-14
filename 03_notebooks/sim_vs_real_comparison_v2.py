#!/usr/bin/env python3
# sim_vs_real_comparison_v2.py -- Corrected comparison with:
# - Phase-normalised Pearson correlation
# - Z-score normalised DTW distance
# - PSD similarity with safe frequency bounds
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import h5py
import numpy as np
import glob
from scipy import signal as spsig
from scipy.stats import pearsonr
from scipy.interpolate import interp1d
from dtaidistance import dtw

SIM_DIR  = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/'
REAL_DIR = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/real/'
OUT_DIR  = '/home/ahmad/Projects/msc-fault-detection-ur5/05_results/'

HOME_Q    = np.array([0.00, -1.57, 0.00, -1.57, 0.00, 0.00])
THRESHOLD = 0.08

# ── Load data ────────────────────────────────────────────────────────────────
sim_files  = sorted(glob.glob(SIM_DIR  + 'normal_payload0.0_speed100_trial001.h5'))
real_files = sorted(glob.glob(REAL_DIR + 'real_normal_payload0.53_speed100_trial001.h5'))

if not sim_files:
    print("ERROR: No sim file found. Check path.")
    exit(1)
if not real_files:
    # Fallback to old archive
    real_files = sorted(glob.glob(
        REAL_DIR + 'v1_departure_sync/real_normal_payload0.0_speed100_trial001.h5'))
    if real_files:
        print("NOTE: Using archived v1 real data (timing mismatch -- "
              "re-collect Week 6 data for corrected comparison)")

if not real_files:
    print("ERROR: No real file found. Check path.")
    exit(1)

sim_fp  = sim_files[0]
real_fp = real_files[0]
print(f"Sim  file: {sim_fp}")
print(f"Real file: {real_fp}")

with h5py.File(sim_fp, 'r') as f:
    sim_js = f['joint_states'][:]
    sim_te = f['tracking_error'][:]
    sim_ee = f['ee_pose'][:]

with h5py.File(real_fp, 'r') as f:
    real_js = f['joint_states'][:]
    real_te = f['tracking_error'][:]
    real_ee = f['ee_pose'][:]

# Downsample sim 500 Hz → 125 Hz
sim_js_ds = sim_js[::4, :]
sim_te_ds = sim_te[::4, :]
sim_ee_ds = sim_ee[::4, :]

t_sim  = np.linspace(0, 16, len(sim_js_ds))
t_real = np.linspace(0, 16, len(real_js))

# ── Figure 1: Time-domain comparison ─────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(16, 10))
fig.suptitle(
    'Simulation vs Real UR5 -- Normal Inspection Cycle\n'
    'LEFT: Simulation (500 Hz → 125 Hz)    '
    'RIGHT: Real UR5 (RTDE 125 Hz)',
    fontsize=12)

rows = [
    (sim_js_ds[:, 2],       real_js[:, 2],
     'Shoulder Lift Position j1_pos (rad)'),
    (sim_te_ds[:, 2]*1000,  real_te[:, 2]*1000,
     'Tracking Error Elbow te_j2 (mrad)'),
    (sim_ee_ds[:, 3],       real_ee[:, 3],
     'EE Pose Z position (m)'),
]

for row, (sd, rd, title) in enumerate(rows):
    axes[row, 0].plot(t_sim,  sd, color='#1A6EBF', lw=0.8)
    axes[row, 1].plot(t_real, rd, color='#1A7A4A', lw=0.8)
    for col in range(2):
        src = 'Sim' if col == 0 else 'Real'
        axes[row, col].set_title(f'{src} -- {title}', fontsize=10)
        axes[row, col].set_xlabel('Time (s)')
        axes[row, col].grid(True, alpha=0.3)

plt.tight_layout()
out1 = OUT_DIR + 'W6_sim_vs_real_comparison_v2.png'
fig.savefig(out1, dpi=150)
plt.close()
print(f"Saved: {out1}")

# ── Figure 2: PSD comparison (CORRECTED) ────────────────────────────────────
# Key rule: for PSD comparison, always use ORIGINAL sim data at 500 Hz.
# Simple decimation (sim_te[::4]) causes aliasing that corrupts the PSD.
# Downsampling with anti-aliasing is for the ML dataset (data_combiner.py),
# NOT for spectral analysis.

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PSD Comparison -- Sim vs Real (Corrected)\n'
             'Sim: native 500 Hz | Real: native 125 Hz | '
             'Plots overlap in 0-10 Hz diagnostic band',
             fontsize=12)

# Left panel: elbow effort/current
# Different units (Nm vs A) -- shape comparison only
f_s, p_s = spsig.welch(sim_js[:, 15],   fs=500, nperseg=512)  # original 500 Hz
f_r, p_r = spsig.welch(real_js[:, 15],  fs=125, nperseg=128)  # native 125 Hz
axes[0].semilogy(f_s, p_s, '#1A6EBF', label='Sim (effort, Nm) 500 Hz', lw=1.2)
axes[0].semilogy(f_r, p_r, '#1A7A4A', label='Real (current, A) 125 Hz', lw=1.2)
axes[0].set(xlabel='Frequency (Hz)', ylabel='PSD',
            title='Elbow channel PSD\n(different units -- shape comparison only)',
            xlim=(0, 10))
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# Right panel: tracking error -- SAME units, direct comparison
# Use original 500 Hz sim data to avoid aliasing
f_ts, p_ts = spsig.welch(sim_te[:, 2],  fs=500, nperseg=512)  # original 500 Hz
f_tr, p_tr = spsig.welch(real_te[:, 2], fs=125, nperseg=128)  # native 125 Hz
axes[1].semilogy(f_ts, p_ts, '#1A6EBF', label='Sim te_j2 (rad) 500 Hz',  lw=1.2)
axes[1].semilogy(f_tr, p_tr, '#1A7A4A', label='Real te_j2 (rad) 125 Hz', lw=1.2)
axes[1].set(xlabel='Frequency (Hz)', ylabel='PSD',
            title='Tracking error te_j2 PSD\n'
                  '(same units rad\u00b2/Hz -- direct comparison)',
            xlim=(0, 10))
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
out2 = OUT_DIR + 'W6_sim_vs_real_fft_v2.png'
fig.savefig(out2, dpi=150)
plt.close()
print(f"Saved: {out2}")

# ── Quantitative analysis ─────────────────────────────────────────────────────
print("\n=== Quantitative Comparison ===\n")

def get_motion_segment(js, col):
    moving = np.any(np.abs(js[:, 1:7] - HOME_Q) > THRESHOLD, axis=1)
    idx    = np.where(moving)[0]
    if len(idx) == 0:
        return js[:, col]
    return js[idx[0]:idx[-1]+1, col]

def zscore(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-8 else x * 0

# Phase-normalised Pearson correlation
print("Phase-normalised Pearson correlation (motion segment, shape comparison):")
print(f"  {'Joint':<10}  {'Correlation':>12}  {'Interpretation'}")
print("  " + "-"*50)
corrs = []
for j in range(6):
    col      = j + 1
    sim_seg  = get_motion_segment(sim_js_ds, col)
    real_seg = get_motion_segment(real_js,   col)
    n        = min(len(sim_seg), len(real_seg))
    t_norm   = np.linspace(0, 1, n)
    sim_n    = interp1d(np.linspace(0,1,len(sim_seg)),  sim_seg)(t_norm)
    real_n   = interp1d(np.linspace(0,1,len(real_seg)), real_seg)(t_norm)
    r, _     = pearsonr(sim_n, real_n)
    corrs.append(r)
    label    = '✓ similar' if r > 0.80 else ('— moderate' if r > 0.60 else '✗ low')
    print(f"  j{j}_pos:     {r:>12.4f}  {label}")
print(f"  {'Mean':>10}:  {np.mean(corrs):>12.4f}")

# Z-score normalised DTW distance
print(f"\nNormalised DTW distance (z-score per joint, lower = more similar):")
print(f"  {'Joint':<10}  {'DTW/length':>12}  {'Interpretation'}")
print("  " + "-"*50)
for j in range(6):
    col      = j + 1
    sim_seg  = get_motion_segment(sim_js_ds, col)
    real_seg = get_motion_segment(real_js,   col)
    n        = min(len(sim_seg), len(real_seg))
    t_norm   = np.linspace(0, 1, n)
    sim_n    = interp1d(np.linspace(0,1,len(sim_seg)),  sim_seg)(t_norm)
    real_n   = interp1d(np.linspace(0,1,len(real_seg)), real_seg)(t_norm)
    sim_z    = zscore(sim_n).astype(np.double)
    real_z   = zscore(real_n).astype(np.double)
    d        = dtw.distance(sim_z, real_z) / n
    label    = '✓ similar' if d < 0.05 else ('— moderate' if d < 0.15 else '✗ different')
    print(f"  j{j}_pos:     {d:>12.4f}  {label}")

# PSD similarity (safe bounds)
# In the PSD similarity loop -- use sim_te (500 Hz), not sim_te_ds
print(f"\nTracking error PSD correlation (0-3 Hz, log scale):")
print(f"  {'Channel':<10}  {'PSD r':>8}  Interpretation")
print("  " + "-"*40)

for j in range(6):
    # Use ORIGINAL sim tracking error at 500 Hz
    ts, ps = spsig.welch(sim_te[:, j],  fs=500, nperseg=512)   # ← original
    tr, pr = spsig.welch(real_te[:, j], fs=125, nperseg=128)   # ← native

    f_upper = min(ts.max(), tr.max()) * 0.98
    f_upper = min(f_upper, 3.0)
    f_eval  = np.linspace(0.1, f_upper, 50)

    try:
        f_s_n    = interp1d(ts, ps, bounds_error=False,
                            fill_value='extrapolate')(f_eval)
        f_r_n    = interp1d(tr, pr, bounds_error=False,
                            fill_value='extrapolate')(f_eval)
        r_psd, _ = pearsonr(np.log10(np.abs(f_s_n)+1e-12),
                            np.log10(np.abs(f_r_n)+1e-12))
        label    = '✓ near-identical' if r_psd > 0.90 else \
                   ('✓ similar' if r_psd > 0.80 else '— moderate')
        print(f"  te_j{j}:      {r_psd:>8.4f}  {label}")
    except Exception as e:
        print(f"  te_j{j}:      skipped ({e})")

print("\nKey finding: PSD similarity is the primary validation metric.")
print("Position correlation is affected by MoveJ vs cubic-spline interpolation.")
print("DTW (normalised) and PSD correlation are the correct comparison metrics.")
print("\nDone.")
