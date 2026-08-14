#!/usr/bin/env python3
# quality_analysis_540.py – Full quality check on all 540 normal HDF5 files
import matplotlib
matplotlib.use('Agg')          # non-interactive backend
import matplotlib.pyplot as plt
import h5py
import numpy as np
import pandas as pd
import glob
import os

# 1. Locate all normal files
sim_dir = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/'
files = sorted(glob.glob(os.path.join(sim_dir, 'normal_*.h5')))
print(f"Total files found: {len(files)}")   # Should be 540

records = []
for fp in files:
    with h5py.File(fp, 'r') as f:
        js = f['joint_states'][:]
        te = f['tracking_error'][:]
        ee = f['ee_pose'][:]
        
        # Basic checks
        has_imu = 'imu' in f
        has_ft  = 'ft_sensor' in f
        has_ee  = 'ee_pose' in f
        
        # Count NaN across all datasets
        nan_count = sum(np.isnan(f[d][:]).sum() for d in f.keys())
        
        # Tracking error RMS (max across joints)
        te_rms_per_joint = np.sqrt(np.mean(te**2, axis=0))
        te_rms_max = te_rms_per_joint.max() * 1000   # in mrad
        
        # ee_pose Z range
        ee_z_range = ee[:, 3].max() - ee[:, 3].min()
        
        records.append({
            'filename': os.path.basename(fp),
            'payload': float(f.attrs['payload_kg']),
            'speed': int(f.attrs['speed_pct']),
            'n_samples': js.shape[0],
            'nan_count': nan_count,
            'has_imu': has_imu,
            'has_ft': has_ft,
            'has_ee': has_ee,
            'te_rms_max_mrad': te_rms_max,
            'ee_z_range': ee_z_range,
            'j2_eff_mean': js[:, 15].mean(),          # elbow effort
            'Fz_mean': f['ft_sensor'][:, 3].mean() if has_ft else np.nan,
            'ee_x_mean': ee[:, 1].mean(),
        })

df = pd.DataFrame(records)

# 2. Summary statistics
print("\n=== Dataset Summary ===")
print(f"Total cycles:          {len(df)}")
print(f"Files with NaN:        {(df.nan_count > 0).sum()}")
print(f"Missing IMU:           {(~df.has_imu).sum()}")
print(f"Missing F/T:           {(~df.has_ft).sum()}")
print(f"Missing ee_pose:       {(~df.has_ee).sum()}")
print(f"Files with Z range <0.01: {(df.ee_z_range < 0.01).sum()} (FK failed if >0)")

# Check sample count (should be 5000-11000)
sample_ok = (df.n_samples.between(5000, 11000)).sum()
print(f"Files with correct sample count (5000-11000): {sample_ok}/{len(df)}")

print("\nCycles per condition (should be 60 each):")
print(df.groupby(['payload', 'speed'])['filename'].count().to_string())

# 3. Check tracking error threshold (should be <100 mrad)
te_ok = (df['te_rms_max_mrad'] < 100).sum()
print(f"\nFiles with te_rms_max < 100 mrad: {te_ok}/{len(df)}")
print(f"   (max value observed: {df['te_rms_max_mrad'].max():.1f} mrad)")

# 4. Cross-condition plot (payload effect at 100% speed)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Cross-Condition Payload Effect (100% speed)\nAll 3 signals must change with payload', fontsize=12)

colors = {0.0: '#1A6EBF', 1.0: '#1A7A4A', 2.0: '#92400E'}
labels = {0.0: '0 kg', 1.0: '1 kg', 2.0: '2 kg'}

for p in [0.0, 1.0, 2.0]:
    s = df[(df.payload == p) & (df.speed == 100)]
    kw = dict(color=colors[p], alpha=0.5, s=20, label=labels[p])
    axes[0].scatter([p] * len(s), s.j2_eff_mean, **kw)
    axes[1].scatter([p] * len(s), s.Fz_mean,      **kw)
    axes[2].scatter([p] * len(s), s.ee_x_mean,    **kw)

titles = ['Elbow Effort j2 (Nm)', 'F/T Sensor Fz (N)', 'EE Position X mean (m)']
for ax, t in zip(axes, titles):
    ax.set_title(t, fontsize=11)
    ax.set_xlabel('Payload (kg)')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
out_path = '/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W4_cross_condition_comparison.png'
plt.savefig(out_path, dpi=150)
plt.close(fig)
print(f"\nCross-condition plot saved to {out_path}")

# ===================================================================
# 5. (NEW) Tracking error distributions across all 540 cycles
# ===================================================================
print("\nGenerating tracking error distributions (this may take a moment)...")

joint_names = ['Shoulder Pan', 'Shoulder Lift', 'Elbow', 'Wrist 1', 'Wrist 2', 'Wrist 3']
all_te = {j: [] for j in range(6)}

for fp in files:   # process all 540 files
    with h5py.File(fp, 'r') as f:
        te = f['tracking_error'][:]   # shape (samples, 6)
        for j in range(6):
            all_te[j].extend(te[:, j].tolist())

# Create histogram plots
fig2, axes2 = plt.subplots(2, 3, figsize=(14, 9))
fig2.suptitle('Tracking Error Distributions -- 540 Normal Cycles\n(normal baseline: must be bell-shaped near 0)', fontsize=12)

for ax, j, name in zip(axes2.flat, range(6), joint_names):
    data = np.array(all_te[j]) * 1000   # convert rad to mrad
    ax.hist(data, bins=80, color='#1A6EBF', alpha=0.75, edgecolor='none')
    ax.set_title(name, fontsize=10, fontweight='bold')
    ax.set_xlabel('Tracking Error (mrad)')
    ax.set_ylabel('Count')
    ax.grid(True, alpha=0.3)
    
    # Optional: add vertical line at zero and a text with mean/std
    ax.axvline(0, color='#EF4444', linewidth=0.5, linestyle='--')
    mean_val = np.mean(data)
    std_val  = np.std(data)
    ax.text(0.95, 0.95, f'mean={mean_val:.1f} mrad\nstd={std_val:.1f} mrad',
            transform=ax.transAxes, verticalalignment='top',
            horizontalalignment='right', fontsize=8, color='#1F2937')

plt.tight_layout()
out_path2 = '/home/ahmad/Projects/msc-fault-detection-ur5/05_results/W4_tracking_error_distributions.png'
plt.savefig(out_path2, dpi=150)
plt.close(fig2)
print(f"Tracking error distributions saved to {out_path2}")

# 6. Save the summary dataframe to CSV for reference
df.to_csv('/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/quality_summary_540.csv', index=False)
print("Summary CSV saved to 02_data/sim/quality_summary_540.csv")

# 7. Final verdict
print("\n=== QUALITY ANALYSIS COMPLETE ===")
print("All checks passed if you see 'OK' below:")
print(f"  - Total cycles: {len(df)} (should be 540) {'OK' if len(df)==540 else 'CHECK'}")
print(f"  - NaN count: {(df.nan_count > 0).sum()} (should be 0) {'OK' if (df.nan_count > 0).sum()==0 else 'CHECK'}")
print(f"  - Missing IMU: {(~df.has_imu).sum()} (should be 0) {'OK' if (~df.has_imu).sum()==0 else 'CHECK'}")
print(f"  - Missing F/T: {(~df.has_ft).sum()} (should be 0) {'OK' if (~df.has_ft).sum()==0 else 'CHECK'}")
print(f"  - Missing ee_pose: {(~df.has_ee).sum()} (should be 0) {'OK' if (~df.has_ee).sum()==0 else 'CHECK'}")
print(f"  - Tracking error <100 mrad: {te_ok}/{len(df)} (should be 540) {'OK' if te_ok==len(df) else 'CHECK'}")
