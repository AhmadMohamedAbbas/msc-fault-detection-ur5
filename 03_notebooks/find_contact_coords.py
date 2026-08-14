import h5py
import numpy as np
import glob
import os

# Find any normal HDF5 file
sim_dir = os.path.join(os.path.dirname(__file__), '02_data', 'sim')
files = sorted(glob.glob(os.path.join(sim_dir, 'normal_payload0.0_speed100_trial*.h5')))

if not files:
    # If no speed100, pick any normal file
    files = sorted(glob.glob(os.path.join(sim_dir, 'normal_*.h5')))

if not files:
    print("No normal HDF5 files found in 02_data/sim/")
    exit(1)

fp = files[0]
print(f"Using file: {fp}")

with h5py.File(fp, 'r') as f:
    ee = f['ee_pose'][:]   # columns: time, x, y, z, roll, pitch, yaw

t0 = ee[0, 0]
t_rel = ee[:, 0] - t0

# WP2 occurs at t=7.0s, WP3 at t=9.5s
mask = (t_rel >= 7.0) & (t_rel <= 9.5)
segment = ee[mask]

print(f"Samples in WP2-WP3 segment: {len(segment)}")
print(f"X range: {segment[:,1].min():.3f} to {segment[:,1].max():.3f} m")
print(f"Y range: {segment[:,2].min():.3f} to {segment[:,2].max():.3f} m")
print(f"Z range: {segment[:,3].min():.3f} to {segment[:,3].max():.3f} m")

mid_idx = len(segment) // 2
print(f"\nMidpoint position (use as obstacle centre):")
print(f"x={segment[mid_idx,1]:.3f}, y={segment[mid_idx,2]:.3f}, z={segment[mid_idx,3]:.3f}")
