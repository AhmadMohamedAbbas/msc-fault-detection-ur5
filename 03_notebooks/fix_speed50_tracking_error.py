#!/usr/bin/env python3
# fix_speed50_tracking_error.py
# Recomputes tracking_error for all speed050 real robot files
# using the corrected get_target_position (dwell not scaled)

import h5py, numpy as np, glob, os

REAL_COMBINED = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/combined/'

HOME_DWELL = 2.0
MOTION_WAYPOINTS = [
    ([0.00, -1.57,  0.00, -1.57,  0.00,  0.00],  0.000),
    ([0.50, -1.20,  0.80, -1.80, -0.50,  0.00],  2.631),
    ([0.80, -0.90,  1.10, -1.50, -0.80,  0.30],  4.188),
    ([0.00, -0.80,  1.20, -1.40,  0.00,  0.00],  6.784),
    ([-0.80,-0.90,  1.10, -1.50,  0.80, -0.30],  9.385),
    ([-0.50,-1.20,  0.80, -1.80,  0.50,  0.00], 10.936),
    ([0.00, -1.57,  0.00, -1.57,  0.00,  0.00], 13.535),
]

def get_target_corrected(t_rel, speed_factor):
    if t_rel <= HOME_DWELL:
        return np.array(MOTION_WAYPOINTS[0][0])
    t_motion = t_rel - HOME_DWELL
    mtimes = [wp[1] * speed_factor for wp in MOTION_WAYPOINTS]
    mposns = [np.array(wp[0]) for wp in MOTION_WAYPOINTS]
    if t_motion <= mtimes[0]:  return mposns[0].copy()
    if t_motion >= mtimes[-1]: return mposns[-1].copy()
    for i in range(len(mtimes)-1):
        if mtimes[i] <= t_motion <= mtimes[i+1]:
            a = (t_motion - mtimes[i]) / (mtimes[i+1] - mtimes[i])
            return mposns[i]*(1-a) + mposns[i+1]*a
    return mposns[-1].copy()

# Speed factor mapping
speed_to_factor = {100: 1.00, 75: 1.33, 50: 2.00}

# Find all real robot files
files = sorted(glob.glob(REAL_COMBINED + 'combined_real_*.h5'))
fixed = 0

for fp in files:
    with h5py.File(fp, 'r') as f:
        spd    = int(f.attrs.get('speed_pct', 100))
        src    = str(f.attrs.get('data_source', ''))

    # Only fix real robot speed050 files
    if src != 'real_ur5_rtde' or spd != 50:
        continue

    speed_factor = speed_to_factor[spd]

    with h5py.File(fp, 'r+') as f:
        js = np.array(f['joint_states'][:])   # (N, 19)
        t0 = js[0, 0]
        new_te = np.zeros((len(js), 6))

        for idx in range(len(js)):
            t_rel  = js[idx, 0] - t0
            q_meas = js[idx, 1:7]
            q_tgt  = get_target_corrected(t_rel, speed_factor)
            new_te[idx] = q_tgt - q_meas

        # Overwrite tracking_error dataset
        del f['tracking_error']
        ds = f.create_dataset('tracking_error', data=new_te, compression='gzip')
        ds.attrs['columns'] = [f'te_j{i}' for i in range(6)]
        ds.attrs['formula'] = 'te_j(t) = target_j(t) - actual_q_j(t)'
        ds.attrs['note']    = 'Recomputed with corrected dwell-aware interpolation'

    fixed += 1
    if fixed % 10 == 0 or fixed == 1:
        te_rms = np.sqrt(np.mean(new_te**2)) * 1000
        print(f'[{fixed}] {os.path.basename(fp)}  te_rms={te_rms:.1f} mrad')

print(f'\nFixed {fixed} files.')
