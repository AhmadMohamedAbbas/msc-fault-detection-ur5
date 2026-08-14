#!/usr/bin/env python3
# sim_vs_real_comparison.py – Compare simulation and real normal cycles
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import h5py
import numpy as np
import glob
from scipy import signal as spsig
import os

# ------------------------------------------------------------
# Find one sim and one real normal file
# ------------------------------------------------------------
sim_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/'
real_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/real/'

sim_files = sorted(glob.glob(os.path.join(sim_dir, 'normal_payload0.0_speed100_trial*.h5')))
real_files = sorted(glob.glob(os.path.join(real_dir, 'real_normal_payload0.0_speed100_trial*.h5')))

if not sim_files:
    print("No simulation normal files found in", sim_dir)
    exit(1)
if not real_files:
    print("No real normal files found in", real_dir)
    exit(1)

sim_fp = sim_files[0]
real_fp = real_files[0]

print(f"Simulation file: {sim_fp}")
print(f"Real file:       {real_fp}")

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
with h5py.File(sim_fp, 'r') as f:
    sim_js = f['joint_states'][:]
    sim_te = f['tracking_error'][:]
    # sim_ft = f['ft_sensor'][:]    # F/T sensor disabled on real robot
    sim_ee = f['ee_pose'][:]

with h5py.File(real_fp, 'r') as f:
    real_js = f['joint_states'][:]
    real_te = f['tracking_error'][:]
    # real_ft = f['ft_sensor'][:]   # F/T sensor disabled on real robot
    real_ee = f['ee_pose'][:]

# Normalise time axis to start at 0
t_sim = (sim_js[:, 0] - sim_js[0, 0])
t_real = (real_js[:, 0] - real_js[0, 0])

# ------------------------------------------------------------
# Figure 1: 3x2 panel comparison (F/T removed)
# ------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(16, 10))
fig.suptitle(
    'Simulation vs Real UR5 -- Normal Inspection Cycle\n'
    'LEFT: Simulation (Gazebo, 500 Hz)    RIGHT: Real UR5 (RTDE, 125 Hz)',
    fontsize=13)

channels = [
    (sim_js[:, 2],  real_js[:, 2],  'Shoulder Lift Position (j1_pos, rad)'),
    (sim_te[:, 2] * 1000, real_te[:, 2] * 1000, 'Tracking Error Elbow te_j2 (mrad)'),
    (sim_ee[:, 3],  real_ee[:, 3],  'EE Pose Z position (m)'),
]

for row, (sim_data, real_data, title) in enumerate(channels):
    axes[row, 0].plot(t_sim, sim_data, color='#1A6EBF', lw=0.8)
    axes[row, 1].plot(t_real, real_data, color='#1A7A4A', lw=0.8)
    axes[row, 0].set_title(f'Sim -- {title}', fontsize=10)
    axes[row, 1].set_title(f'Real -- {title}', fontsize=10)
    for ax in axes[row]:
        ax.set_xlabel('Time (s)')
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W6_sim_vs_real_comparison.png', dpi=150)
plt.close()
print("Saved: W6_sim_vs_real_comparison.png  (dissertation Figure 4.4)")

# ------------------------------------------------------------
# Figure 2: PSD comparison (elbow + tracking error)
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PSD Comparison -- Elbow Joint Current/Effort\nSim vs Real: frequency content should be similar', fontsize=12)

# Sim: elbow effort (col 15, ~500 Hz)
f_sim, psd_sim = spsig.welch(sim_js[:, 15], fs=500, nperseg=512)
axes[0].semilogy(f_sim, psd_sim, color='#1A6EBF', label='Simulation (effort)')

# Real: elbow current (col 15 = j2_cur, 125 Hz)
f_real, psd_real = spsig.welch(real_js[:, 15], fs=125, nperseg=128)
axes[0].semilogy(f_real, psd_real, color='#1A7A4A', label='Real UR5 (current)')
axes[0].set_xlabel('Frequency (Hz)')
axes[0].set_ylabel('PSD')
axes[0].set_title('Elbow channel PSD (sim effort vs real current)')
axes[0].legend()
axes[0].set_xlim(0, 10)
axes[0].grid(True, alpha=0.3)

# Tracking error PSD
f_s, p_s = spsig.welch(sim_te[:, 2], fs=500, nperseg=512)
f_r, p_r = spsig.welch(real_te[:, 2], fs=125, nperseg=128)
axes[1].semilogy(f_s, p_s, color='#1A6EBF', label='Sim tracking error j2')
axes[1].semilogy(f_r, p_r, color='#1A7A4A', label='Real tracking error j2')
axes[1].set_xlabel('Frequency (Hz)')
axes[1].set_ylabel('PSD')
axes[1].set_title('Tracking error te_j2 PSD -- Sim vs Real')
axes[1].legend()
axes[1].set_xlim(0, 10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W6_sim_vs_real_fft.png', dpi=150)
plt.close()
print("Saved: W6_sim_vs_real_fft.png  (dissertation Figure 4.5)")

# ------------------------------------------------------------
# Quick correlation check (optional)
# ------------------------------------------------------------
# Resample sim to 125 Hz to match real:
sim_js_resampled = sim_js[::4, :]   # 500 Hz → 125 Hz (every 4th sample)
t_sim_resampled = t_sim[::4]

# Compare shoulder lift position
min_len = min(len(t_sim_resampled), len(t_real))
corr = np.corrcoef(sim_js_resampled[:min_len, 2], real_js[:min_len, 2])[0, 1]

print(f"\nCorrelation (j1_pos): {corr:.4f}")
print("If correlation > 0.8, simulation and real are highly similar.")
