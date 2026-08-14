#!/usr/bin/env python3
# plot_5_sources.py -- corrected version using real timestamps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import h5py, glob, os

sim_dir = '../02_data/sim/'
files   = sorted(glob.glob(os.path.join(sim_dir, 'normal_payload0.0_speed100_trial*.h5')))
if not files:
    print("No test files found."); exit()

fp = files[0]
print(f"Loading: {fp}")

with h5py.File(fp, 'r') as f:
    js  = f['joint_states'][:]     # (8100, 19): col 0 = time
    imu = f['imu'][:]              # (2000, 11): col 0 = time
    ft  = f['ft_sensor'][:]        # (2000,  7): col 0 = time
    te  = f['tracking_error'][:]   # (8100,  6): no time col
    ee  = f['ee_pose'][:]          # (8100,  7): col 0 = time

# Use a common time zero -- the first joint_states timestamp
t0 = js[0, 0]

# Each dataset's time axis in seconds from cycle start:
t_js  = js[:,  0] - t0       # joint_states time
t_imu = imu[:, 0] - t0      # IMU time  (will span 0-16s correctly)
t_ft  = ft[:,  0] - t0       # F/T time  (will span 0-16s correctly)
t_te  = js[:,  0] - t0       # tracking_error shares joint_states clock
t_ee  = ee[:,  0] - t0       # ee_pose shares joint_states clock

# Verify sample counts and rates so you can see them clearly:
print(f"\nDataset sample counts and effective rates:")
print(f"  joint_states:    {len(js):5d} samples  ({len(js)/16:.0f} Hz)")
print(f"  imu:             {len(imu):5d} samples  ({len(imu)/16:.0f} Hz)")
print(f"  ft_sensor:       {len(ft):5d} samples  ({len(ft)/16:.0f} Hz)")
print(f"  tracking_error:  {len(te):5d} samples  ({len(te)/16:.0f} Hz)")
print(f"  ee_pose:         {len(ee):5d} samples  ({len(ee)/16:.0f} Hz)")

fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True)
fig.suptitle(
    'All 5 Data Sources:  1 Normal Cycle (46-channel pipeline)\n'
    'X-axis: real time in seconds from cycle start',
    fontsize=13)

# Panel 1: Shoulder Lift position
axes[0].plot(t_js, js[:, 2], color='#1A6EBF', linewidth=0.9)
axes[0].set_title('Joint States: Shoulder Lift Position (j1_pos, rad)')
axes[0].set_ylabel('rad')
axes[0].grid(True, alpha=0.3)

# Panel 2: IMU -- now spans full 16s correctly
axes[1].plot(t_imu, imu[:, 9], color='#1A7A4A', linewidth=0.9)
axes[1].set_title('IMU: Linear Acceleration Z at tool0 (m/s^2)  [~125 Hz]')
axes[1].set_ylabel('m/s^2')
axes[1].grid(True, alpha=0.3)

# Panel 3: F/T Force Z -- now spans full 16s correctly
axes[2].plot(t_ft, ft[:, 3], color='#92400E', linewidth=0.9)
axes[2].set_title('F/T Sensor: Force Z at wrist (N)  [~125 Hz]')
axes[2].set_ylabel('N')
axes[2].grid(True, alpha=0.3)

# Panel 4: Tracking error on elbow joint
axes[3].plot(t_te, te[:, 2] * 1000, color='#5B21B6', linewidth=0.9)
axes[3].axhline(0, color='#EF4444', linewidth=0.5, linestyle='--')
axes[3].set_title('Tracking Error: Elbow (te_j2, mrad) - Our Novel Contribution  [~500 Hz]')
axes[3].set_ylabel('mrad')
axes[3].grid(True, alpha=0.3)

# Panel 5: EE Pose Z position
axes[4].plot(t_ee, ee[:, 3], color='#0F766E', linewidth=0.9)
axes[4].set_title('EE Pose: Z position (metres)  [~500 Hz]')
axes[4].set_ylabel('m')
axes[4].set_xlabel('Time (seconds from cycle start)')
axes[4].grid(True, alpha=0.3)

# Mark the 7 waypoint times for reference:
waypoint_times = [2.0, 4.5, 7.0, 9.5, 12.0, 14.0, 16.0]
wp_names = ['WP0\nhome', 'WP1\nleft', 'WP2\nfwd-L', 'WP3\ncentre',
            'WP4\nfwd-R', 'WP5\nright', 'WP6\nhome']
for t, name in zip(waypoint_times, wp_names):
    for ax in axes:
        ax.axvline(t, color='#94A3B8', linewidth=0.5, linestyle=':')
axes[0].set_xticks(waypoint_times)
axes[4].set_xticks(waypoint_times)

plt.tight_layout()
out_path = '../05_results/W4_all5_sources_1cycle.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"\nPlot saved to {out_path}")
print("Expected: all 5 panels now span the full 16-second cycle correctly.")
