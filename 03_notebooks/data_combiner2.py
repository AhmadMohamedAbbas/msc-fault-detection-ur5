#!/usr/bin/env python3
# data_combiner.py -- Combine simulation and real robot HDF5 datasets
#
# WHAT IT DOES:
#   Simulation files (~500 Hz, 46 channels):
#     - Drops IMU (10ch) and F/T sensor (6ch) datasets
#     - Downsamples joint_states, tracking_error, ee_pose using anti-aliasing
#       decimation (scipy.signal.decimate with Chebyshev IIR filter)
#       from ~500 Hz → 125 Hz (factor 4)
#     - Saves to combined/ with source label 'simulation_downsampled'
#
#   Real robot files (125 Hz, 30 channels):
#     - Already correct rate and channel count
#     - Copies with source label 'real_ur5_rtde'
#
# OUTPUT: 30-channel combined HDF5 files at unified 125 Hz
#   Channels kept:  joint_states (18) + tracking_error (6) + ee_pose (6) = 30
#   Channels dropped: IMU (10, sim-only) + F/T (6, firmware incompatible)
#   Features:       144 per window (72 time + 24 freq + 30 te + 0 ft + 18 ee)
#
# USAGE:
#   python3 03_notebooks/data_combiner.py
#   python3 03_notebooks/data_combiner.py --sim-dir /path/to/sim
#                                          --real-dir /path/to/real
#                                          --out-dir /path/to/combined
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import h5py
import numpy as np
import glob
import os
import argparse
from datetime import datetime
from scipy.signal import decimate

# ── Default paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = '/home/ahmad/Projects/msc-fault-detection-ur5'
DEFAULT_SIM  = os.path.join(PROJECT_ROOT, '02_data', 'sim2')
DEFAULT_REAL = os.path.join(PROJECT_ROOT, '02_data', 'real2')
DEFAULT_OUT  = os.path.join(PROJECT_ROOT, '02_data', 'combined2')

DECIMATE_FACTOR = 4       # 500 Hz → 125 Hz
TARGET_HZ       = 125     # unified output rate
N_CHANNELS      = 30      # joint_states 18 + tracking_error 6 + ee_pose 6


# ── Utility functions ─────────────────────────────────────────────────────────

def safe_decimate(arr, q=4):
    """
    Downsample a 1D or 2D array using anti-aliasing IIR decimation.

    scipy.signal.decimate applies a Chebyshev type I low-pass filter at
    0.8 × Nyquist of the output rate before downsampling. This prevents
    aliasing of high-frequency content that would corrupt the PSD and
    time-domain features.

    DO NOT replace this with simple slicing (arr[::4]) — that causes
    aliasing that corrupts spectral content above 62.5 Hz into the 0-10 Hz
    diagnostic band.

    Parameters
    ----------
    arr : ndarray, shape (N,) or (N, cols)
    q   : int, decimation factor (4 = 500 Hz → 125 Hz)

    Returns
    -------
    ndarray, shape (N//q,) or (N//q, cols)
    """
    if arr.ndim == 1:
        return decimate(arr.astype(np.float64), q=q, zero_phase=True)

    cols_out = []
    for col in range(arr.shape[1]):
        cols_out.append(
            decimate(arr[:, col].astype(np.float64), q=q, zero_phase=True)
        )
    return np.column_stack(cols_out)


def verify_file(fp):
    """Quick structural check on a combined HDF5 file."""
    errors = []
    with h5py.File(fp, 'r') as f:
        datasets = list(f.keys())

        if 'joint_states'   not in datasets: errors.append('missing joint_states')
        if 'tracking_error' not in datasets: errors.append('missing tracking_error')
        if 'ee_pose'        not in datasets: errors.append('missing ee_pose')
        if 'ft_sensor'      in datasets:     errors.append('ft_sensor should be excluded')
        if 'imu'            in datasets:     errors.append('imu should be excluded')

        if 'joint_states' in datasets:
            js = f['joint_states'][:]
            if js.shape[1] != 19:
                errors.append(f'joint_states: expected 19 cols, got {js.shape[1]}')
            n = js.shape[0]
        else:
            n = 0

        if 'tracking_error' in datasets:
            te = f['tracking_error'][:]
            if te.shape[1] != 6:
                errors.append(f'tracking_error: expected 6 cols, got {te.shape[1]}')
            te_rms = np.sqrt(np.mean(te ** 2)) * 1000
        else:
            te_rms = 0

        if 'ee_pose' in datasets:
            ee = f['ee_pose'][:]
            if ee.shape[1] != 7:
                errors.append(f'ee_pose: expected 7 cols, got {ee.shape[1]}')

        source     = f.attrs.get('data_source', 'unknown')
        fault_type = f.attrs.get('fault_type',  'none')

    return {
        'n_samples':   n,
        'te_rms_mrad': round(te_rms, 1),
        'source':      source,
        'fault_type':  fault_type,
        'ok':          len(errors) == 0,
        'errors':      errors,
    }


# ── Per-file processors ───────────────────────────────────────────────────────

def process_sim_file(fp_in, fp_out):
    """
    Convert one simulation HDF5 file to the combined format.
    Drops IMU and F/T datasets. Anti-alias decimates the rest.
    """
    with h5py.File(fp_in, 'r') as f:
        js    = f['joint_states'][:]    # (N, 19): timestamp + 18 channels
        te    = f['tracking_error'][:]  # (N, 6):  no timestamp
        ee    = f['ee_pose'][:]         # (N, 7):  timestamp + 6 channels
        # imu and ft_sensor intentionally NOT read
        attrs = dict(f.attrs)

    n_orig = js.shape[0]

    # Anti-aliasing decimation: 500 Hz → 125 Hz
    js_ds = safe_decimate(js, q=DECIMATE_FACTOR)
    te_ds = safe_decimate(te, q=DECIMATE_FACTOR)
    ee_ds = safe_decimate(ee, q=DECIMATE_FACTOR)

    n_out = js_ds.shape[0]

    with h5py.File(fp_out, 'w') as f_out:
        # Attributes
        f_out.attrs['data_source']     = 'simulation_downsampled'
        f_out.attrs['original_hz']     = 500
        f_out.attrs['target_hz']       = TARGET_HZ
        f_out.attrs['decimate_factor'] = DECIMATE_FACTOR
        f_out.attrs['decimate_method'] = 'scipy.signal.decimate zero_phase Chebyshev IIR'
        f_out.attrs['label']           = attrs.get('label',       'normal')
        f_out.attrs['fault_type']      = attrs.get('fault_type',  'none')
        f_out.attrs['severity']        = attrs.get('severity',    'none')
        f_out.attrs['payload_kg']      = attrs.get('payload_kg',  0.0)
        f_out.attrs['speed_pct']       = attrs.get('speed_pct',   100)
        f_out.attrs['cycle_num']       = attrs.get('cycle_num',   0)
        f_out.attrs['timestamp']       = datetime.now().isoformat()
        f_out.attrs['n_samples_orig']  = n_orig
        f_out.attrs['n_samples']       = n_out
        f_out.attrs['total_channels']  = N_CHANNELS
        f_out.attrs['imu_available']   = False
        f_out.attrs['ft_available']    = False
        f_out.attrs['imu_excluded']    = 'IMU not available on real UR5e'
        f_out.attrs['ft_excluded']     = 'OptiForce firmware v3.1 required (not installed)'

        # joint_states
        ds = f_out.create_dataset('joint_states', data=js_ds,
                                  compression='gzip', compression_opts=1)
        ds.attrs['columns'] = (
            ['time'] +
            [f'j{i}_pos' for i in range(6)] +
            [f'j{i}_vel' for i in range(6)] +
            [f'j{i}_eff' for i in range(6)]
        )
        ds.attrs['effort_unit'] = 'Nm (simulation joint torque)'

        # tracking_error
        ds = f_out.create_dataset('tracking_error', data=te_ds,
                                  compression='gzip', compression_opts=1)
        ds.attrs['columns'] = [f'te_j{i}' for i in range(6)]
        ds.attrs['formula'] = 'te_j(t) = q_target_j(t) - q_actual_j(t)'
        ds.attrs['note']    = 'Novel contribution: controller-residual tracking error'

        # ee_pose
        ds = f_out.create_dataset('ee_pose', data=ee_ds,
                                  compression='gzip', compression_opts=1)
        ds.attrs['columns'] = ['time', 'x_m', 'y_m', 'z_m',
                               'roll_rad', 'pitch_rad', 'yaw_rad']
        ds.attrs['method']  = 'FK via roboticstoolbox UR5 DH model'

    return n_orig, n_out


def process_real_file(fp_in, fp_out):
    """
    Convert one real robot HDF5 file to the combined format.
    Already at 125 Hz and 30 channels -- copies with source label.
    """
    with h5py.File(fp_in, 'r') as f:
        js    = f['joint_states'][:]
        te    = f['tracking_error'][:]
        ee    = f['ee_pose'][:]
        attrs = dict(f.attrs)

    n = js.shape[0]

    with h5py.File(fp_out, 'w') as f_out:
        # Attributes
        f_out.attrs['data_source']    = 'real_ur5_rtde'
        f_out.attrs['robot_platform'] = 'CB-series UR5, Polyscope 3.x'
        f_out.attrs['target_hz']      = TARGET_HZ
        f_out.attrs['label']          = attrs.get('label',      'normal')
        f_out.attrs['fault_type']     = attrs.get('fault_type', 'none')
        f_out.attrs['severity']       = attrs.get('severity',   'none')
        f_out.attrs['payload_kg']     = attrs.get('payload_kg', 0.53)
        f_out.attrs['speed_pct']      = attrs.get('speed_pct',  100)
        f_out.attrs['cycle_num']      = attrs.get('cycle_num',  0)
        f_out.attrs['timestamp']      = datetime.now().isoformat()
        f_out.attrs['n_samples']      = n
        f_out.attrs['total_channels'] = N_CHANNELS
        f_out.attrs['imu_available']  = False
        f_out.attrs['ft_available']   = False
        f_out.attrs['ft_excluded']    = 'OptiForce firmware v3.1 required (not installed)'

        # joint_states
        ds = f_out.create_dataset('joint_states', data=js,
                                  compression='gzip', compression_opts=1)
        ds.attrs['columns'] = (
            ['time'] +
            [f'j{i}_pos' for i in range(6)] +
            [f'j{i}_vel' for i in range(6)] +
            [f'j{i}_cur' for i in range(6)]
        )
        ds.attrs['effort_unit'] = 'A (joint current via RTDE actual_current)'

        # tracking_error
        ds = f_out.create_dataset('tracking_error', data=te,
                                  compression='gzip', compression_opts=1)
        ds.attrs['columns'] = [f'te_j{i}' for i in range(6)]
        ds.attrs['formula'] = 'te_j(t) = q_target_j(t) - q_actual_j(t)'
        ds.attrs['note']    = 'Novel contribution: controller-residual tracking error'

        # ee_pose
        ds = f_out.create_dataset('ee_pose', data=ee,
                                  compression='gzip', compression_opts=1)
        ds.attrs['columns'] = ['time', 'x_m', 'y_m', 'z_m',
                               'roll_rad', 'pitch_rad', 'yaw_rad']
        ds.attrs['method']  = 'FK via roboticstoolbox UR5 DH model'

    return n, n


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Combine sim and real HDF5 files into 30-channel 125 Hz dataset'
    )
    parser.add_argument('--sim-dir',  default=DEFAULT_SIM)
    parser.add_argument('--real-dir', default=DEFAULT_REAL)
    parser.add_argument('--out-dir',  default=DEFAULT_OUT)
    parser.add_argument('--verify',   action='store_true',
                        help='Run verification pass on all output files')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print('=' * 65)
    print('Data Combiner -- Sim + Real → 30-Channel 125 Hz Combined')
    print('=' * 65)
    print(f'Sim input:   {args.sim_dir}')
    print(f'Real input:  {args.real_dir}')
    print(f'Output:      {args.out_dir}')
    print(f'Target rate: {TARGET_HZ} Hz  |  Channels: {N_CHANNELS}')
    print(f'Sim→125Hz:   scipy.signal.decimate (Chebyshev IIR, factor 4)')
    print(f'F/T:         EXCLUDED (OptiForce firmware mismatch)')
    print(f'IMU:         EXCLUDED (sim-only, not on real UR5e)')
    print()

    # ── Collect files ─────────────────────────────────────────────────────────
    sim_files = sorted(glob.glob(os.path.join(args.sim_dir, '*.h5')))

    # Exclude archived v1 files from real directory
    real_files = [
        fp for fp in sorted(glob.glob(os.path.join(args.real_dir, '*.h5')))
        if 'v1_departure_sync' not in fp
        and 'combined_' not in os.path.basename(fp)
    ]

    print(f'Simulation files found:  {len(sim_files)}')
    print(f'Real robot files found:  {len(real_files)}')
    print(f'Total to combine:        {len(sim_files) + len(real_files)}')

    if len(sim_files) == 0 and len(real_files) == 0:
        print('\nERROR: No input files found. Check --sim-dir and --real-dir paths.')
        return

    # ── Process simulation files ──────────────────────────────────────────────
    sim_ok = sim_err = 0
    if sim_files:
        print(f'\n--- Simulation files ({len(sim_files)}) ---')
        for i, fp_in in enumerate(sim_files, 1):
            bname    = os.path.basename(fp_in)
            fp_out   = os.path.join(args.out_dir, 'combined_sim_' + bname)
            try:
                n_orig, n_out = process_sim_file(fp_in, fp_out)
                sim_ok += 1
                if i == 1 or i % 100 == 0 or i == len(sim_files):
                    print(f'  [{i:04d}/{len(sim_files):04d}]  '
                          f'{bname}  '
                          f'{n_orig}→{n_out} samples')
            except Exception as e:
                print(f'  ERROR [{i:04d}] {bname}: {e}')
                sim_err += 1

    # ── Process real robot files ──────────────────────────────────────────────
    real_ok = real_err = 0
    if real_files:
        print(f'\n--- Real robot files ({len(real_files)}) ---')
        for i, fp_in in enumerate(real_files, 1):
            bname  = os.path.basename(fp_in)
            # Strip leading 'real_' to avoid 'combined_real_real_...' filenames
            bname_clean = bname[5:] if bname.startswith('real_') else bname
            fp_out = os.path.join(args.out_dir, 'combined_real_' + bname_clean)
            try:
                n, _ = process_real_file(fp_in, fp_out)
                real_ok += 1
                if i == 1 or i % 50 == 0 or i == len(real_files):
                    print(f'  [{i:04d}/{len(real_files):04d}]  '
                          f'{bname}  {n} samples')
            except Exception as e:
                print(f'  ERROR [{i:04d}] {bname}: {e}')
                real_err += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    combined_files = sorted(glob.glob(os.path.join(args.out_dir, 'combined_*.h5')))
    print(f'\n{"=" * 65}')
    print(f'COMPLETE')
    print(f'  Sim files:   {sim_ok} processed, {sim_err} errors')
    print(f'  Real files:  {real_ok} processed, {real_err} errors')
    print(f'  Total output files: {len(combined_files)}')

    # ── Quick verification ────────────────────────────────────────────────────
    print(f'\n--- Verification (sample files) ---')
    sample = combined_files[:2] + combined_files[-2:]
    all_ok = True
    for fp in sample:
        r = verify_file(fp)
        status = '✓' if r['ok'] else '✗'
        print(f'  {status} {os.path.basename(fp)}')
        print(f'      source={r["source"]}  fault={r["fault_type"]}'
              f'  n={r["n_samples"]}  te_rms={r["te_rms_mrad"]} mrad')
        if not r['ok']:
            all_ok = False
            for err in r['errors']:
                print(f'      ERROR: {err}')

    if args.verify:
        print(f'\n--- Full verification pass ---')
        n_fail = 0
        for fp in combined_files:
            r = verify_file(fp)
            if not r['ok']:
                n_fail += 1
                print(f'  ✗ {os.path.basename(fp)}: {r["errors"]}')
        print(f'  {len(combined_files) - n_fail}/{len(combined_files)} files OK')

    # ── Label distribution ────────────────────────────────────────────────────
    print(f'\n--- Label distribution in combined dataset ---')
    from collections import Counter
    labels = Counter()
    sources = Counter()
    for fp in combined_files:
        with h5py.File(fp, 'r') as f:
            labels[str(f.attrs.get('fault_type', 'none'))] += 1
            sources[str(f.attrs.get('data_source', 'unknown'))] += 1

    print(f'  By source:')
    for k, v in sorted(sources.items()):
        print(f'    {k}: {v} files')
    print(f'  By fault type:')
    for k, v in sorted(labels.items()):
        print(f'    {k}: {v} files')

    print(f'\n  Next step: python3 03_notebooks/extract_features.py \\')
    print(f'               --input-dir {args.out_dir}')


if __name__ == '__main__':
    main()
