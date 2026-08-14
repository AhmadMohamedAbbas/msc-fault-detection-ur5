#!/usr/bin/env python3
# sim_vs_real_comparison_v2.py -- Updated comparison with phase-normalised
# correlation, DTW distance, and PSD similarity.
# Uses corrected timing: both sim and real now start with 2s home dwell.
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
REAL_DIR = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/real/v1_departure_sync/'
OUT_DIR  = '/home/ahmad/Projects/msc-fault-detection-ur5/05_results/'

HOME_Q    = np.array([0.00, -1.57, 0.00, -1.57, 0.00, 0.00])
THRESHOLD = 0.08

# Load files
sim_fp  = sorted(glob.glob(SIM_DIR  + 'normal_payload0.0_speed100_trial001.h5'))[0]
real_fp = sorted(glob.glob(REAL_DIR + 'real_normal_payload0.0_speed100_trial001.h5'))[0]

print(f"Sim file:  {sim_fp}")
print(f"Real file: {real_fp}")

with h5py.File(sim_fp, 'r') as f:
    sim_js = f['joint_states'][:]
    sim_te = f['tracking_error'][:]
    sim_ee = f['ee_pose'][:]

with h5py.File(real_fp, 'r') as f:
    real_js = f['joint_states'][:]
    real_te = f['tracking_error'][:]
    real_ee = f['ee_pose'][:]

# Downsample sim to 125 Hz
sim_js_ds = sim_js[::4, :]
sim_te_ds = sim_te[::4, :]
sim_ee_ds = sim_ee[::4, :]

# Normalised time axes
t_sim  = np.linspace(0, 16, len(sim_js_ds))
t_real = np.linspace(0, 16, len(real_js))

# ── Figure 1: 3-panel time-domain comparison ─────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(16, 10))
fig.suptitle(
    'Simulation vs Real UR5 -- Normal Inspection Cycle (Corrected Timing)\n'
    'Both start with 2s home dwell | LEFT: Simulation (500Hz ds to 125Hz) '
    '   RIGHT: Real UR5 (RTDE 125Hz)',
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
        axes[row, col].axvspan(0, 2, alpha=0.1, color='grey',
                               label='Home dwell (2s)')
        axes[row, col].grid(True, alpha=0.3)
    axes[row, 0].legend(fontsize=8)

plt.tight_layout()
fig.savefig(OUT_DIR + 'W6_sim_vs_real_comparison_v2.png', dpi=150)
plt.close()
print("Saved: W6_sim_vs_real_comparison_v2.png")

# ── Figure 2: PSD comparison ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PSD Comparison -- Sim vs Real (Corrected Timing)\n'
             'Key validation: tracking error spectral content', fontsize=12)

# Elbow effort/current PSD
f_s, p_s = spsig.welch(sim_js_ds[:, 15], fs=125, nperseg=256)
f_r, p_r = spsig.welch(real_js[:, 15],   fs=125, nperseg=128)
axes[0].semilogy(f_s, p_s, color='#1A6EBF', label='Sim (effort, Nm)', lw=1.2)
axes[0].semilogy(f_r, p_r, color='#1A7A4A', label='Real (current, A)', lw=1.2)
axes[0].set(xlabel='Frequency (Hz)', ylabel='PSD',
            title='Elbow channel -- effort (sim) vs current (real)\n'
                  '(Different physical units -- shape comparison only)',
            xlim=(0, 10))
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# Tracking error PSD (same units, direct comparison)
f_ts, p_ts = spsig.welch(sim_te_ds[:, 2], fs=125, nperseg=256)
f_tr, p_tr = spsig.welch(real_te[:, 2],   fs=125, nperseg=128)
axes[1].semilogy(f_ts, p_ts, color='#1A6EBF', label='Sim te_j2', lw=1.2)
axes[1].semilogy(f_tr, p_tr, color='#1A7A4A', label='Real te_j2', lw=1.2)
axes[1].set(xlabel='Frequency (Hz)', ylabel='PSD',
            title='Tracking error te_j2 PSD\n(Same units rad -- direct comparison)',
            xlim=(0, 10))
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR + 'W6_sim_vs_real_fft_v2.png', dpi=150)
plt.close()
print("Saved: W6_sim_vs_real_fft_v2.png")

# ── Correlation + DTW analysis ────────────────────────────────────────────────
print("\n=== Quantitative Comparison ===\n")

def get_motion_segment(js, col):
    """Extract motion-only segment (trim home dwells at both ends)."""
    moving = np.any(np.abs(js[:, 1:7] - HOME_Q) > THRESHOLD, axis=1)
    idx    = np.where(moving)[0]
    if len(idx) == 0: return js[:, col]
    return js[idx[0]:idx[-1]+1, col]

print("Phase-normalised Pearson correlation (motion segment only):")
print(f"  Joint   Correlation   Interpretation")
print("  " + "-"*45)
corr_results = {}
for j in range(6):
    col      = j + 1
    sim_seg  = get_motion_segment(sim_js_ds, col)
    real_seg = get_motion_segment(real_js,   col)
    n        = min(len(sim_seg), len(real_seg))
    t_norm   = np.linspace(0, 1, n)
    sim_n    = interp1d(np.linspace(0,1,len(sim_seg)),  sim_seg)(t_norm)
    real_n   = interp1d(np.linspace(0,1,len(real_seg)), real_seg)(t_norm)
    r, _     = pearsonr(sim_n, real_n)
    interp   = 'similar' if r > 0.8 else ('moderate' if r > 0.6 else 'low')
    print(f"  j{j}_pos:   {r:.4f}        {interp}")
    corr_results[f'j{j}'] = r

print(f"\nMean correlation: {np.mean(list(corr_results.values())):.4f}")

print("\nDTW distance (lower = more similar trajectory shape):")
print(f"  Joint   DTW distance")
print("  " + "-"*25)
dtw_results = {}
for j in range(6):
    col      = j + 1
    sim_seg  = get_motion_segment(sim_js_ds, col)
    real_seg = get_motion_segment(real_js,   col)
    n        = min(len(sim_seg), len(real_seg))
    t_norm   = np.linspace(0, 1, n)
    sim_n    = interp1d(np.linspace(0,1,len(sim_seg)),  sim_seg)(t_norm)
    real_n   = interp1d(np.linspace(0,1,len(real_seg)), real_seg)(t_norm)
    d        = dtw.distance(sim_n.astype(np.double),
                            real_n.astype(np.double))
    print(f"  j{j}_pos:   {d:.4f}")
    dtw_results[f'j{j}'] = d

print(f"\nTracking error PSD similarity (0-3 Hz band):")
for j in range(6):
    ts, ps = spsig.welch(sim_te_ds[:, j], fs=125, nperseg=256)
    tr, pr = spsig.welch(real_te[:, j],   fs=125, nperseg=128)

    # Use safe upper limit: minimum of both frequency axes max values
    f_upper = min(ts.max(), tr.max()) * 0.99   # 0.99 keeps us safely inside range
    f_upper = min(f_upper, 3.0)                # cap at 3 Hz

    mask_s = (ts >= 0) & (ts <= f_upper)
    mask_r = (tr >= 0) & (tr <= f_upper)
    n      = min(mask_s.sum(), mask_r.sum())

    if n > 2:
        f_eval = np.linspace(0.1, f_upper, n)   # start at 0.1 not 0 to avoid DC
        try:
            f_s_n    = interp1d(ts[mask_s], ps[mask_s],
                                bounds_error=False, fill_value='extrapolate')(f_eval)
            f_r_n    = interp1d(tr[mask_r], pr[mask_r],
                                bounds_error=False, fill_value='extrapolate')(f_eval)
            r_psd, _ = pearsonr(np.log10(np.abs(f_s_n) + 1e-12),
                                np.log10(np.abs(f_r_n) + 1e-12))
            print(f"  te_j{j} PSD (0-{f_upper:.1f} Hz, log): {r_psd:.4f}  "
                  f"{'✓ similar' if r_psd > 0.85 else '— check signal'}")
        except Exception as e:
            print(f"  te_j{j}: skipped ({e})")

print("\nDone. Figures saved to 05_results/")
