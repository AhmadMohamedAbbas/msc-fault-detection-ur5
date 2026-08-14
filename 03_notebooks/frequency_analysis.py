#!/usr/bin/env python3
# frequency_analysis.py – FFT/PSD/CWT/ee_pose comparison for Week 5

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Use non-interactive backend – no windows, just saves files
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import glob
from scipy import signal as spsig
import pywt

sim_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/'
FS = 125

def load_effort(pattern, joint_col=15, n_files=10):
    segs = []
    for fp in sorted(glob.glob(sim_dir + pattern))[:n_files]:
        with h5py.File(fp, 'r') as f:
            segs.append(f['joint_states'][:, joint_col])
    return np.concatenate(segs)

# ---------- 1. FFT + PSD ----------
signals = {
    'Normal':          load_effort('normal_payload0.0_speed100*.h5'),
    'Payload (mild)':  load_effort('fault_payload*mild*.h5'),
    'Friction (mild)': load_effort('fault_friction*mild*.h5'),
    'Contact (mild)':  load_effort('fault_contact*mild*.h5'),
    'Drift (mild)':    load_effort('fault_drift*mild*.h5'),
}
colors = ['#1A6EBF', '#1A7A4A', '#92400E', '#991B1B', '#5B21B6']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Frequency Analysis: Elbow Joint Effort (j2_eff)\nNormal vs all 4 fault types (mild severity)', fontsize=12)

for (label, sig), col in zip(signals.items(), colors):
    freqs = np.fft.rfftfreq(len(sig), d=1/FS)
    fft_mag = np.abs(np.fft.rfft(sig)) / len(sig)
    
    # FFT: skip DC component (index 0) so it doesn't dominate
    axes[0].plot(freqs[1:], fft_mag[1:], label=label, alpha=0.75, lw=0.9, color=col)
    
    # PSD (Welch) unchanged
    f, psd = spsig.welch(sig, fs=FS, nperseg=256, noverlap=128)
    axes[1].semilogy(f, psd, label=label, alpha=0.75, lw=0.9, color=col)

# Formatting: zoom x-axis, add log scale to FFT panel
axes[0].set_yscale('log')          # log scale reveals smaller peaks
axes[0].set_xlim(0, 5)             # zoom to 0-5 Hz (your PSD shows content there)
axes[1].set_xlim(0, 5)

for ax, title in zip(axes, ['FFT Magnitude (DC removed)', 'PSD: Welch method (log scale)']):
    ax.set_xlabel('Frequency (Hz)')
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('05_results/W5_fft_psd_fault_comparison.png', dpi=150)
plt.close()
print("Saved W5_fft_psd_fault_comparison.png")

# ---------- 2. CWT time-frequency ----------

# Load normal and friction signals (first 500 samples = 4 seconds at 125 Hz)
normal_fp = sorted(glob.glob(sim_dir + 'normal_payload0.0_speed100*001.h5'))[0]
friction_fp = sorted(glob.glob(sim_dir + 'fault_friction*mild*001.h5'))[0]

with h5py.File(normal_fp, 'r') as f:
    sig_normal = f['joint_states'][:500, 15]
with h5py.File(friction_fp, 'r') as f:
    sig_friction = f['joint_states'][:500, 15]

scales = np.linspace(6, 100, 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))   # taller figure = more room

signals = [sig_normal, sig_friction]
titles = ['Normal', 'Friction Fault (mild)']

for ax, sig, title in zip(axes, signals, titles):
    coeffs, freqs = pywt.cwt(sig, scales, 'morl', sampling_period=1/FS)
    power = np.abs(coeffs) ** 2
    trim = int(0.05 * power.shape[1])
    power_trim = power[:, trim:-trim]
    t_trim = np.arange(power_trim.shape[1]) / FS
    log_power = np.log10(power_trim + 1e-6)
    im = ax.pcolormesh(t_trim, freqs, log_power, shading='auto', cmap='hot')
    ax.set_ylim(0, 15)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)  # pad pushes title down
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.grid(True, alpha=0.3)

# Reserve space for titles at the top
fig.subplots_adjust(top=0.80, bottom=0.12)

fig.suptitle('Continuous Wavelet Transform: Elbow Effort\n'
             'Time-frequency: friction fault oscillation localised in time',
             fontsize=13, y=0.97)

cbar = plt.colorbar(im, ax=axes, orientation='vertical', pad=0.05, shrink=0.8)
cbar.set_label('log10 power', fontsize=11)

plt.savefig('05_results/W5_cwt_normal_vs_friction.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved W5_cwt_normal_vs_friction.png")

# ---------- 3. ee_pose trajectory comparison ----------
fig = plt.figure(figsize=(12, 5))
ax3d = fig.add_subplot(121, projection='3d')
ax2d = fig.add_subplot(122)

# Plot order: use different line styles and z-order to make all visible
plot_specs = [
    ('normal_payload0.0_speed100*001.h5', 'Normal', '#7ED676', '-', 2.2, 1),  # thicker, highest zorder
    ('fault_friction*moderate*001.h5', 'Friction (moderate)', '#991B1B','--', 1, 3 ),
    ('fault_contact*moderate*001.h5',  'Contact (moderate)',  '#1A6EBF','-',  1, 2 )
    
]

for pattern, label, color, ls, lw, z in plot_specs:
    fp = sorted(glob.glob(sim_dir + pattern))[0]
    with h5py.File(fp, 'r') as f:
        ee = f['ee_pose'][:]
    ax3d.plot(ee[:,1], ee[:,2], ee[:,3], label=label, color=color,
              linestyle=ls, lw=lw, alpha=0.85, zorder=z)
    ax2d.plot(ee[:,1], ee[:,3], label=label, color=color,
              linestyle=ls, lw=lw, alpha=0.85, zorder=z)

ax3d.set_xlabel('X (m)'); ax3d.set_ylabel('Y (m)'); ax3d.set_zlabel('Z (m)')
ax3d.set_title('ee_pose 3D trajectory: Normal vs Faults')
ax3d.legend(fontsize=8)
ax2d.set_xlabel('X (m)'); ax2d.set_ylabel('Z (m)')
ax2d.set_title('ee_pose X-Z plane (side view)')
ax2d.legend(fontsize=9); ax2d.grid(True, alpha=0.3)
plt.suptitle('End-Effector Position Trajectories: Normal vs Fault Types\n(ee_pose via FK)', fontsize=11)
plt.tight_layout()
plt.savefig('05_results/W5_ee_pose_fault_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved W5_ee_pose_fault_comparison.png")
