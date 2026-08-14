#!/usr/bin/env python3
# fix_all_real_tracking_error.py
# Recomputes tracking_error for ALL real robot files using corrected calibration

import h5py, numpy as np, glob, os

REAL_RAW_DIR  = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/real/'
COMBINED_DIR  = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/combined/'

CALIBRATED_MOTION_TIME = 13.535

MOTION_WAYPOINTS = [
    ([0.00, -1.57,  0.00, -1.57,  0.00,  0.00],  0.000),
    ([0.50, -1.20,  0.80, -1.80, -0.50,  0.00],  2.631),
    ([0.80, -0.90,  1.10, -1.50, -0.80,  0.30],  4.188),
    ([0.00, -0.80,  1.20, -1.40,  0.00,  0.00],  6.784),
    ([-0.80,-0.90,  1.10, -1.50,  0.80, -0.30],  9.385),
    ([-0.50,-1.20,  0.80, -1.80,  0.50,  0.00], 10.936),
    ([0.00, -1.57,  0.00, -1.57,  0.00,  0.00], 13.535),
]

SPEED_PARAMS = {
    100: {'home_dwell': 3.237, 'speed_ratio': 9.067  / 13.535},
    75:  {'home_dwell': 3.646, 'speed_ratio': 12.764 / 13.535},
    50:  {'home_dwell': 4.465, 'speed_ratio': 20.151 / 13.535},
}


def get_target(t_rel, speed_pct):
    p = SPEED_PARAMS[speed_pct]
    if t_rel <= p['home_dwell']:
        return np.array(MOTION_WAYPOINTS[0][0])
    t_m   = t_rel - p['home_dwell']
    times = [wp[1] * p['speed_ratio'] for wp in MOTION_WAYPOINTS]
    posns = [np.array(wp[0]) for wp in MOTION_WAYPOINTS]
    if t_m <= times[0]:  return posns[0].copy()
    if t_m >= times[-1]: return posns[-1].copy()
    for i in range(len(times)-1):
        if times[i] <= t_m <= times[i+1]:
            a = (t_m - times[i]) / (times[i+1] - times[i])
            return posns[i]*(1-a) + posns[i+1]*a
    return posns[-1].copy()


def fix_file(fp):
    with h5py.File(fp, 'r') as f:
        js    = np.array(f['joint_states'][:])
        spd   = int(f.attrs.get('speed_pct', 100))
        src   = str(f.attrs.get('data_source', ''))

    if src != 'real_ur5_rtde':
        return None   # skip simulation files

    if spd not in SPEED_PARAMS:
        print(f"  Unknown speed {spd}%: {os.path.basename(fp)}")
        return None

    t0     = js[0, 0]
    new_te = np.zeros((len(js), 6))

    for idx in range(len(js)):
        t_rel       = js[idx, 0] - t0
        q_meas      = js[idx, 1:7]
        q_tgt       = get_target(t_rel, spd)
        new_te[idx] = q_tgt - q_meas

    with h5py.File(fp, 'r+') as f:
        del f['tracking_error']
        ds = f.create_dataset('tracking_error', data=new_te, compression='gzip')
        ds.attrs['columns'] = [f'te_j{i}' for i in range(6)]
        ds.attrs['formula'] = 'te_j(t) = target_j(t) - actual_q_j(t)'
        ds.attrs['calibration_note'] = (
            'Recomputed with corrected SPEED_PARAMS. '
            'Original MOTION_WAYPOINTS calibrated at ~67% Teach Pendant speed. '
            f'speed_pct={spd}, home_dwell={SPEED_PARAMS[spd]["home_dwell"]:.3f}s, '
            f'speed_ratio={SPEED_PARAMS[spd]["speed_ratio"]:.4f}'
        )

    te_rms = np.sqrt(np.mean(new_te**2)) * 1000
    return te_rms


# ── Fix raw real/ files ────────────────────────────────────────────────────
print("=== Fixing raw real robot files ===")
raw_files = [fp for fp in glob.glob(REAL_RAW_DIR + 'real_*.h5')
             if 'v2_bad' not in fp and 'v3_bad' not in fp]
raw_files.sort()

fixed_raw = 0
te_by_speed = {100: [], 75: [], 50: []}

for fp in raw_files:
    te_rms = fix_file(fp)
    if te_rms is not None:
        with h5py.File(fp, 'r') as f:
            spd = int(f.attrs.get('speed_pct', 100))
        te_by_speed.get(spd, []).append(te_rms)
        fixed_raw += 1

print(f"Fixed {fixed_raw} raw files.")
print()
for spd, vals in sorted(te_by_speed.items()):
    if vals:
        print(f"  speed {spd}%: te_rms mean={np.mean(vals):.1f}  "
              f"range={min(vals):.1f}-{max(vals):.1f} mrad  ({len(vals)} files)")

# ── Fix combined/ files ────────────────────────────────────────────────────
print()
print("=== Fixing combined real robot files ===")
comb_files = sorted(glob.glob(COMBINED_DIR + 'combined_real_*.h5'))

fixed_comb = 0
for fp in comb_files:
    te_rms = fix_file(fp)
    if te_rms is not None:
        fixed_comb += 1

print(f"Fixed {fixed_comb} combined files.")
print()
print("Done. Run verify_combined_dataset.py to confirm all te_rms are in normal range.")
