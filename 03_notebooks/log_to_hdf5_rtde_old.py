#!/usr/bin/env python3
# log_to_hdf5_rtde.py -- Real UR5 RTDE Data Logger
# Syncs ONCE at start (home → departure), then records all cycles
# back-to-back with no checks between them.
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import rtde_receive
import h5py
import numpy as np
import argparse
import time
import os
from datetime import datetime
import roboticstoolbox as rtb

_ROBOT = rtb.models.UR5()
# HARDWARE NOTE: OptiForce HEX-70-XE F/T sensor (~200g) + two adapter plates (~80g)
# + Robotiq Wrist Camera (230g) permanently mounted = 0.53 kg baseline load.
# This baseline is present in all sessions and included in --payload labels.
# e.g. --payload 0.53 = baseline only, --payload 1.34 = baseline + gripper (0.81 kg). ed. All payload labels below are EXTRA weight
# added ON TOP of the camera baseline.
# Real total payload = payload_label + 0.23 kg camera
# OptiForce sensor mass (if known) also add here.

# Home position [j0..j5] in radians
HOME_Q = [0.00, -1.57, 0.00, -1.57, 0.00, 0.00]

# Constant home dwell (Wait(2.0) in Polyscope, never scaled)
HOME_DWELL = 2.0

# Raw MOTION times (without dwell) -- calibrated from RTDE measurement:
MOTION_WAYPOINTS = [
    ([0.00, -1.57,  0.00, -1.57,  0.00,  0.00],  0.000),  # WP0 (home at departure)
    ([0.50, -1.20,  0.80, -1.80, -0.50,  0.00],  2.631),  # WP1
    ([0.80, -0.90,  1.10, -1.50, -0.80,  0.30],  4.188),  # WP2
    ([0.00, -0.80,  1.20, -1.40,  0.00,  0.00],  6.784),  # WP3
    ([-0.80,-0.90,  1.10, -1.50,  0.80, -0.30],  9.385),  # WP4
    ([-0.50,-1.20,  0.80, -1.80,  0.50,  0.00], 10.936),  # WP5
    ([0.00, -1.57,  0.00, -1.57,  0.00,  0.00], 13.535),  # WP6 (home)
]

HOME_THRESHOLD   = 0.08   # rad -- within this = robot is at home
DEPART_THRESHOLD = 0.10   # rad -- beyond this = robot has left home


def get_target_position(t_rel, speed_factor=1.0):
    """
    Correct interpolation that separates the constant home dwell
    from the speed-scaled motion segment.

    Cycle structure:
      t = 0.0 to HOME_DWELL:         robot at home (Wait command, NOT scaled)
      t = HOME_DWELL onward:         robot in motion (times scaled by speed_factor)
    """
    # During home dwell -- target is home position, regardless of speed
    if t_rel <= HOME_DWELL:
        return np.array(MOTION_WAYPOINTS[0][0])

    # During motion -- scale ONLY the motion times
    t_motion = t_rel - HOME_DWELL    # time elapsed since departure

    motion_times  = [wp[1] * speed_factor for wp in MOTION_WAYPOINTS]
    motion_posns  = [np.array(wp[0])      for wp in MOTION_WAYPOINTS]

    if t_motion <= motion_times[0]:
        return motion_posns[0].copy()
    if t_motion >= motion_times[-1]:
        return motion_posns[-1].copy()

    for i in range(len(motion_times) - 1):
        if motion_times[i] <= t_motion <= motion_times[i + 1]:
            alpha = (t_motion - motion_times[i]) / (motion_times[i + 1] - motion_times[i])
            return motion_posns[i] * (1.0 - alpha) + motion_posns[i + 1] * alpha

    return motion_posns[-1].copy()

def get_cycle_duration(speed_factor=1.0):
    MOTION_DURATION = 13.535   # measured from RTDE calibration
    return HOME_DWELL + MOTION_DURATION * speed_factor + 0.465
    # At 100%: 2.0 + 13.535 + 0.465 = 16.0s
    # At  75%: 2.0 + 18.047 + 0.465 = 20.5s
    # At  50%: 2.0 + 27.070 + 0.465 = 29.5s

def is_at_home(q):
    return all(abs(q[i] - HOME_Q[i]) < HOME_THRESHOLD for i in range(6))

def is_away_from_home(q):
    return any(abs(q[i] - HOME_Q[i]) > DEPART_THRESHOLD for i in range(6))

def initial_sync(rtde_r):
    """
    Wait for robot to arrive at home, start recording immediately.
    REQUIRES: Wait(2.0) at START of Polyscope loop body before first MoveJ.
    Recording starts at home arrival so cycle = [0-2s home] + [2-15.5s motion].
    This matches simulation cycle structure exactly.
    """
    print("  [SYNC] Waiting for robot to arrive at home...", end='', flush=True)
    t0 = time.time()
    while True:
        if time.time() - t0 > 120:
            print(" TIMEOUT (120s). Is the robot programme running?")
            return None
        q = list(rtde_r.getActualQ())
        if is_at_home(q):
            t = time.time()
            print(f" HOME ✓  Recording starts immediately\n")
            return t
        time.sleep(0.02)

def record_cycle(rtde_r, t_cycle_start, cycle_duration, speed_factor):
    """
    Record exactly cycle_duration seconds of data starting from t_cycle_start.
    Returns dict of buffers.
    No checks -- just reads 125 Hz for the duration.
    """
    joint_buf = []
    te_buf    = []
    ee_buf    = []

    while time.time() - t_cycle_start < cycle_duration:
        now   = time.time()
        t_rel = now - t_cycle_start

        q       = np.array(rtde_r.getActualQ())
        qd      = np.array(rtde_r.getActualQd())
        current = np.array(rtde_r.getActualCurrent())
        # tcp_f = np.array(rtde_r.getActualTCPForce())  # disabled

        target         = get_target_position(t_rel, speed_factor)
        tracking_error = target - q

        try:
            T      = _ROBOT.fkine(q)
            pos    = T.t
            rpy    = T.rpy(unit='rad')
            ee_row = [now, pos[0], pos[1], pos[2], rpy[0], rpy[1], rpy[2]]
        except Exception:
            ee_row = [now, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        joint_buf.append([now] + q.tolist() + qd.tolist() + current.tolist())
        te_buf.append(tracking_error.tolist())
        ee_buf.append(ee_row)

        time.sleep(1.0 / 125.0)

    return {
        'joint_buf': joint_buf,
        'te_buf':    te_buf,
        'ee_buf':    ee_buf,
    }

def save_hdf5(buffers, cycle_num, args, output_dir, cycle_duration, speed_factor):
    js = np.array(buffers['joint_buf'])
    te = np.array(buffers['te_buf'])
    ee = np.array(buffers['ee_buf'])

    fault_type = getattr(args, 'fault_type', 'none')
    severity   = getattr(args, 'severity',   'none')

    if fault_type != 'none':
        fname = (f"real_fault_{fault_type}_payload{args.payload:.1f}"
                 f"_speed{args.speed:03d}_{severity}"
                 f"_trial{cycle_num:03d}.h5")
    else:
        fname = (f"real_normal_payload{args.payload:.1f}"
                 f"_speed{args.speed:03d}_trial{cycle_num:03d}.h5")

    fpath = os.path.join(output_dir, fname)
    os.makedirs(output_dir, exist_ok=True)

    with h5py.File(fpath, 'w') as hf:
        hf.attrs['label']          = args.label
        hf.attrs['payload_kg']     = args.payload
        hf.attrs['speed_pct']      = args.speed
        hf.attrs['cycle_num']      = cycle_num
        hf.attrs['timestamp']      = datetime.now().isoformat()
        hf.attrs['n_samples']      = len(js)
        hf.attrs['data_source']    = 'real_ur5_rtde'
        hf.attrs['fault_type']     = fault_type
        hf.attrs['severity']       = severity
        hf.attrs['total_channels'] = 30
        hf.attrs['imu_available']  = False
        hf.attrs['cycle_duration'] = cycle_duration
        hf.attrs['speed_factor']   = speed_factor
        hf.attrs['waypoint_times'] = [wp[1] for wp in MOTION_WAYPOINTS]
        hf.attrs['home_dwell']     = HOME_DWELL

        ds = hf.create_dataset('joint_states', data=js, compression='gzip')
        ds.attrs['columns'] = (
            ['time'] +
            [f'j{i}_pos' for i in range(6)] +
            [f'j{i}_vel' for i in range(6)] +
            [f'j{i}_cur' for i in range(6)]
        )
        ds.attrs['note'] = 'j*_cur = joint current (A), proxy for effort'

        # F/T sensor disabled
        hf.attrs['ft_sensor_available'] = False
        hf.attrs['ft_sensor_note'] = (
            'OptiForce URCap firmware version mismatch (requires v3.1). '
            'F/T data excluded from dataset.'
        )
        hf.attrs['total_channels'] = 30   # 18 joint + 6 tracking_error + 6 ee_pose

        ds_te = hf.create_dataset('tracking_error', data=te, compression='gzip')
        ds_te.attrs['columns'] = [f'te_j{i}' for i in range(6)]
        ds_te.attrs['formula'] = 'te_j(t) = target_j(t) - actual_q_j(t)'

        ds_ee = hf.create_dataset('ee_pose', data=ee, compression='gzip')
        ds_ee.attrs['columns'] = ['time', 'x_m', 'y_m', 'z_m',
                                   'roll_rad', 'pitch_rad', 'yaw_rad']
        ds_ee.attrs['method']  = 'FK via roboticstoolbox UR5 model'

    te_rms = np.sqrt(np.mean(te ** 2)) * 1000
    print(f"  [{cycle_num:03d}/{args.n_cycles}] "
          f"{len(js)} samples  "
          f"te_rms={te_rms:.1f} mrad  →  {fname}")

def main():
    parser = argparse.ArgumentParser(
        description='Real UR5 RTDE logger -- single sync, then records all cycles'
    )
    parser.add_argument('--robot-ip',   type=str,   required=True,
                        help='Robot IP address')
    parser.add_argument('--payload',    type=float, required=True,
                        help='Payload label in kg (metadata only)')
    parser.add_argument('--speed',      type=int,   required=True,
                        choices=[50, 75, 100],
                        help='Speed label as percentage')
    parser.add_argument('--n-cycles',  type=int,   default=50,
                        help='Number of cycles to collect')
    parser.add_argument('--label',     type=str,   default='normal')
    parser.add_argument('--output-dir', type=str,  default='../02_data/real/')
    parser.add_argument('--fault-type', type=str,  default='none',
                        choices=['none', 'payload', 'friction',
                                 'contact', 'drift'])
    parser.add_argument('--severity',   type=str,  default='none',
                        choices=['none', 'mild', 'moderate', 'severe'])
    parser.add_argument('--start-trial', type=int, default=1,
                        help='Starting trial number for this run (default: 1)')
    args = parser.parse_args()

    start_trial = args.start_trial
    speed_factor = {100: 1.00, 75: 1.33, 50: 2.00}[args.speed]
    cycle_duration = get_cycle_duration(speed_factor)

    # Connect
    print(f"\nConnecting to UR5 at {args.robot_ip}...")
    rtde_r = rtde_receive.RTDEReceiveInterface(args.robot_ip)
    if not rtde_r.isConnected():
        print("ERROR: Cannot connect. Check Ethernet cable and robot IP.")
        return
    print("Connected.\n")

    print(f"Collection plan:")
    print(f"  Cycles:       {args.n_cycles}")
    print(f"  Cycle time:   {cycle_duration:.2f}s")
    print(f"  Speed factor: {speed_factor:.2f}")
    print(f"  Label:        {args.label}")
    print(f"  Fault type:   {args.fault_type} / {args.severity}")
    print(f"  Output:       {args.output_dir}")
    print(f"\nMake sure the robot programme is running in loop on the Teach Pendant.")
    print(f"Press Enter when ready -- logger will sync once then run automatically.")
    input()

    # One-time sync
    first_cycle_start = initial_sync(rtde_r)
    if first_cycle_start is None:
        print("Sync failed. Check robot programme is running. Exiting.")
        rtde_r.disconnect()
        return

    # Record all cycles back-to-back
    t_next_cycle = first_cycle_start
    for cycle_num in range(1, args.n_cycles + 1):
        trial_number = start_trial + cycle_num - 1

        sleep_time = t_next_cycle - time.time()
        if sleep_time > 0:
            time.sleep(sleep_time)
        elif sleep_time < -0.5:
            print(f"  Warning: cycle {cycle_num} started {-sleep_time:.2f}s late")

        actual_start = time.time()
        buffers = record_cycle(rtde_r, actual_start, cycle_duration, speed_factor)
        save_hdf5(buffers, trial_number, args, args.output_dir, cycle_duration, speed_factor)

        t_next_cycle = actual_start + cycle_duration

    print(f"\nCollection complete.")
    print(f"  {args.n_cycles} files saved to {args.output_dir}")
    rtde_r.disconnect()

if __name__ == '__main__':
    main()
