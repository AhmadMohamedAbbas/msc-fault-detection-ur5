#!/usr/bin/env python3
# sim_vs_real_comparison_v3.py -- Final corrected comparison
# Aligns both signals to departure (t=0), uses new calibrated real data,
# adds quantitative metrics on figures.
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

PROJECT = '/home/ahmad/Projects/msc-fault-detection-ur5'
SIM_DIR = f'{PROJECT}/02_data/sim/'
REAL_DIR= f'{PROJECT}/02_data/real/'
OUT_DIR = f'{PROJECT}/05_results/'

HOME_Q    = np.array([0.00, -1.57, 0.00, -1.57, 0.00, 0.00])
THRESHOLD = 0.08

# ── Load files ────────────────────────────────────────────────────────────────
sim_files  = sorted(glob.glob(SIM_DIR  + 'normal_payload0.0_speed100_trial001.h5'))
real_files = sorted(glob.glob(REAL_DIR + 'real_normal_payload0.53_speed100_trial*.h5'))

# Use newest real file (most recently corrected calibration)
if not sim_files:
    print("ERROR: No sim file found."); exit(1)
if not real_files:
    print("ERROR: No real file found."); exit(1)

sim_fp  = sim_files[0]
real_fp = sorted(real_files)[-1]   # newest trial
print(f"Sim:  {sim_fp}")
print(f"Real: {real_fp}")

with h5py.File(sim_fp,  'r') as f:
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

# ── Find departure index in each dataset ──────────────────────────────────────
def find_departure_idx(js):
    """Find first sample where robot has left home."""
    for i in range(len(js)):
        if any(abs(js[i, 1:7] - HOME_Q) > THRESHOLD):
            return max(0, i - 3)   # small buffer
    return 0

def find_motion_end_idx(js, depart_idx):
    """Find last sample where robot is away from home (after mid-trajectory)."""
    mid = (depart_idx + len(js)) // 2
    for i in range(len(js)-1, mid, -1):
        if any(abs(js[i, 1:7] - HOME_Q) > THRESHOLD):
            return i + 3
    return len(js) - 1

sim_depart  = find_departure_idx(sim_js_ds)
real_depart = find_departure_idx(real_js)

sim_end     = find_motion_end_idx(sim_js_ds,  sim_depart)
real_end    = find_motion_end_idx(real_js,     real_depart)

# ── Extract motion-only segments (t=0 at departure) ──────────────────────────
sim_motion_js = sim_js_ds[sim_depart:sim_end,   :]
sim_motion_te = sim_te_ds[sim_depart:sim_end,   :]
sim_motion_ee = sim_ee_ds[sim_depart:sim_end,   :]

real_motion_js = real_js[real_depart:real_end, :]
real_motion_te = real_te[real_depart:real_end, :]
real_motion_ee = real_ee[real_depart:real_end, :]

# Time axes relative to departure
t_sim  = np.arange(len(sim_motion_js))  / 125.0
t_real = np.arange(len(real_motion_js)) / 125.0

print(f"\nMotion segment durations:")
print(f"  Sim:  {t_sim[-1]:.2f}s  ({len(sim_motion_js)} samples)")
print(f"  Real: {t_real[-1]:.2f}s  ({len(real_motion_js)} samples)")

# ── Compute quantitative metrics ──────────────────────────────────────────────
def zscore(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-8 else x * 0

def phase_norm_corr(sig1, sig2):
    """Phase-normalised Pearson correlation."""
    n = min(len(sig1), len(sig2))
    t = np.linspace(0, 1, n)
    s1 = interp1d(np.linspace(0,1,len(sig1)), sig1)(t)
    s2 = interp1d(np.linspace(0,1,len(sig2)), sig2)(t)
    r, _ = pearsonr(s1, s2)
    return r

def dtw_norm(sig1, sig2):
    """Z-score normalised DTW distance per sample."""
    n = min(len(sig1), len(sig2))
    t = np.linspace(0, 1, n)
    s1 = interp1d(np.linspace(0,1,len(sig1)), sig1)(t)
    s2 = interp1d(np.linspace(0,1,len(sig2)), sig2)(t)
    d  = dtw.distance(zscore(s1).astype(np.double),
                      zscore(s2).astype(np.double))
    return d / n

print("\n=== Phase-normalised Pearson correlation (motion segment) ===")
corrs = []
for j in range(6):
    r = phase_norm_corr(sim_motion_js[:, j+1], real_motion_js[:, j+1])
    corrs.append(r)
    print(f"  j{j}_pos: {r:.4f}")
mean_corr = np.mean(corrs)
print(f"  Mean:   {mean_corr:.4f}")

print("\n=== Normalised DTW distance ===")
dtws = []
for j in range(6):
    d = dtw_norm(sim_motion_js[:, j+1], real_motion_js[:, j+1])
    dtws.append(d)
    print(f"  j{j}_pos: {d:.5f}")
mean_dtw = np.mean(dtws)
print(f"  Mean:   {mean_dtw:.5f}")

print("\n=== Tracking error PSD correlation (0-3 Hz) ===")
psd_corrs = []
for j in range(6):
    # Use ORIGINAL sim te at 500 Hz for correct PSD (no aliasing)
    ts, ps = spsig.welch(sim_te[sim_depart*4:sim_end*4, j], fs=500, nperseg=512)
    tr, pr = spsig.welch(real_motion_te[:, j],               fs=125, nperseg=128)
    f_upper = min(ts.max(), tr.max()) * 0.98
    f_upper = min(f_upper, 3.0)
    f_eval  = np.linspace(0.1, f_upper, 50)
    try:
        ps_i = interp1d(ts, ps, bounds_error=False, fill_value='extrapolate')(f_eval)
        pr_i = interp1d(tr, pr, bounds_error=False, fill_value='extrapolate')(f_eval)
        r_psd, _ = pearsonr(np.log10(np.abs(ps_i)+1e-12),
                            np.log10(np.abs(pr_i)+1e-12))
        psd_corrs.append(r_psd)
        print(f"  te_j{j}: {r_psd:.4f}")
    except Exception as e:
        print(f"  te_j{j}: skipped ({e})")
mean_psd = np.mean(psd_corrs) if psd_corrs else 0

# ── Figure 1: Time-domain comparison (motion segment aligned) ─────────────────
fig, axes = plt.subplots(3, 2, figsize=(16, 10))
fig.suptitle(
    'Simulation vs Real UR5 — Normal Inspection Cycle (Motion Segment, t=0 at Departure)\n'
    f'Pearson r = {mean_corr:.3f} (mean all joints) | '
    f'DTW = {mean_dtw:.4f} | '
    f'Tracking error PSD r = {mean_psd:.4f} (0–3 Hz)',
    fontsize=11, y=0.98
)

rows = [
    (sim_motion_js[:, 2],       real_motion_js[:, 2],
     'Shoulder Lift Position j1_pos (rad)'),
    (sim_motion_te[:, 2]*1000,  real_motion_te[:, 2]*1000,
     'Tracking Error Elbow te_j2 (mrad)'),
    (sim_motion_ee[:, 3],       real_motion_ee[:, 3],
     'EE Pose Z position (m)'),
]

colors = ['#1A6EBF', '#1A7A4A']
labels = ['Simulation (500 Hz → 125 Hz)', 'Real UR5 (RTDE 125 Hz)']

for row, (sd, rd, title) in enumerate(rows):
    for col, (sig, t_ax, color, label) in enumerate(
            zip([sd, rd], [t_sim, t_real], colors, labels)):
        axes[row, col].plot(t_ax, sig, color=color, lw=0.9, label=label)
        axes[row, col].set_title(f'{"Sim" if col==0 else "Real"} — {title}',
                                  fontsize=9)
        axes[row, col].set_xlabel('Time from departure (s)')
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].legend(fontsize=7)

        # Annotate correlation on position plots
        if row == 0:
            r_val = corrs[1]   # j1 correlation
            axes[row, col].text(
                0.02, 0.05, f'j1 Pearson r = {r_val:.3f}',
                transform=axes[row, col].transAxes,
                fontsize=8, color='#333333',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
            )

plt.tight_layout()
out1 = f'{OUT_DIR}W6_sim_vs_real_comparison_v3.png'
fig.savefig(out1, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {out1}")

# ── Figure 2: PSD comparison ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    'PSD Comparison — Simulation vs Real UR5 (Motion Segment)\n'
    'Left: Elbow channel (different units — shape only) | '
    'Right: Tracking error te_j2 (same units — direct comparison)',
    fontsize=11
)

# Left: elbow effort/current (different units)
# NOTE: sim uses native 500 Hz to avoid aliasing
sim_eff_motion  = sim_js[sim_depart*4:sim_end*4, 15]   # j2_eff at 500 Hz
real_cur_motion = real_motion_js[:, 15]                  # j2_cur at 125 Hz

f_s, p_s = spsig.welch(sim_eff_motion,  fs=500, nperseg=512)
f_r, p_r = spsig.welch(real_cur_motion, fs=125, nperseg=128)

axes[0].semilogy(f_s, p_s, '#1A6EBF', label='Sim effort (Nm) @ 500 Hz', lw=1.2)
axes[0].semilogy(f_r, p_r, '#1A7A4A', label='Real current (A) @ 125 Hz', lw=1.2)
axes[0].set(xlabel='Frequency (Hz)', ylabel='PSD',
            title='Elbow channel — different units, shape comparison only',
            xlim=(0, 10))
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# Right: tracking error (same units — direct comparison)
# NOTE: sim uses native 500 Hz to avoid aliasing from downsampling
sim_te_motion  = sim_te[sim_depart*4:sim_end*4, 2]   # te_j2 at 500 Hz
real_te_motion = real_motion_te[:, 2]                  # te_j2 at 125 Hz

f_ts, p_ts = spsig.welch(sim_te_motion,  fs=500, nperseg=512)
f_tr, p_tr = spsig.welch(real_te_motion, fs=125, nperseg=128)

axes[1].semilogy(f_ts, p_ts, '#1A6EBF', label='Sim te_j2 (rad) @ 500 Hz', lw=1.2)
axes[1].semilogy(f_tr, p_tr, '#1A7A4A', label='Real te_j2 (rad) @ 125 Hz', lw=1.2)
axes[1].set(xlabel='Frequency (Hz)', ylabel='PSD (rad²/Hz)',
            title=f'Tracking error te_j2 — same units, direct comparison\n'
                  f'PSD correlation (0–3 Hz): r = {psd_corrs[2]:.4f}',
            xlim=(0, 10))
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
out2 = f'{OUT_DIR}W6_sim_vs_real_fft_v3.png'
fig.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out2}")

# ── Final summary ─────────────────────────────────────────────────────────────
print()
print("=" * 55)
print("SUMMARY FOR DISSERTATION SECTION 3.7")
print("=" * 55)
print(f"Phase-normalised Pearson r (mean all joints): {mean_corr:.4f}")
print(f"Normalised DTW distance (mean all joints):    {mean_dtw:.5f}")
print(f"Tracking error PSD r (mean 0-3 Hz):          {mean_psd:.4f}")
print()
print("Interpretation:")
ok_corr = mean_corr > 0.90
ok_dtw  = mean_dtw  < 0.05
ok_psd  = mean_psd  > 0.95
print(f"  Position similarity:  {'✓ High' if ok_corr else '— Moderate'} (r > 0.90 = high)")
print(f"  Shape similarity:     {'✓ Near-identical' if ok_dtw else '— Check'} (DTW < 0.05 = near-identical)")
print(f"  PSD similarity:       {'✓ Near-identical' if ok_psd else '— Check'} (r > 0.95 = near-identical)")
