import h5py
import numpy as np
import glob
import os

def verify_hdf5(filepath):
    with h5py.File(filepath, 'r') as f:
        fname = os.path.basename(filepath)
        n = f['joint_states'].shape[0]
        has_imu = 'imu' in f
        has_ft = 'ft_sensor' in f
        has_te = 'tracking_error' in f
        has_ee = 'ee_pose' in f

        # Count NaN across all datasets
        nan_all = sum(np.isnan(f[d][:]).sum() for d in f.keys())

        # Compute RMS tracking error per joint, then take the max
        te = f['tracking_error'][:]  # shape (samples, 6)
        te_rms_per_joint = np.sqrt(np.mean(te**2, axis=0))  # array of 6 values
        te_rms_max = te_rms_per_joint.max() * 1000  # scalar in mrad

        # Check ee_pose Z values are physically plausible
        ee_z_ok = False
        if has_ee:
            z = f['ee_pose'][:, 3]
            ee_z_ok = (z.max() > 0.1) and (z.min() > -0.5) and z.std() > 0.01

        # All conditions (thresholds updated for ~500 Hz logging)
        all_ok = (5000 < n < 11000) and (nan_all == 0) and has_imu \
                 and has_ft and has_te and has_ee \
                 and (te_rms_max < 100) and ee_z_ok

        print(f"  {fname}")
        print(f"    n={n}  NaN={nan_all}  IMU={has_imu}  FT={has_ft}  TE={has_te}  EE={has_ee}  ee_ok={ee_z_ok}")
        print(f"    te_rms_max = {te_rms_max:.1f} mrad  {'PASS' if te_rms_max < 100 else 'FAIL (threshold 100)'}")
        print(f"    Overall: [{'PASS' if all_ok else 'FAIL'}]")
        return all_ok

# Look for test files (adjust pattern if needed)
sim_dir = '../02_data/sim/'
files = sorted(glob.glob(os.path.join(sim_dir, 'normal_payload0.0_speed100_trial*.h5')))
print(f"Checking {len(files)} test files:\n")
results = [verify_hdf5(fp) for fp in files]
print(f"\nResult: {sum(results)}/{len(results)} PASS")
if all(results):
    print("\n45-channel pipeline fully verified. Ready for Wednesday production collection.")
else:
    print("\nSome files FAILED. Check the output above for details.")
