#!/usr/bin/env python3
# log_to_hdf5.py -- Production HDF5 Data Logger (Week 4+)
# Logs 45 channels simultaneously:
#   /joint_states (18ch) + /imu (9ch) + /ft_sensor (6ch)
#   + tracking_error (6ch, NOVEL) + ee_pose (6ch, FK --)
# Usage:
#   python3 log_to_hdf5.py --payload 0.0 --speed 100 --n-cycles 60 --label normal
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, Imu
from geometry_msgs.msg import Wrench
import h5py
import numpy as np
import argparse
import os
import time
from datetime import datetime
import roboticstoolbox as rtb
from std_msgs.msg import Float64, Bool

# Load UR5 robot model ONCE at module level.
# Loading once here is much faster than loading inside the callback (which runs 125x/second).
_ROBOT = rtb.models.UR5()

# WAYPOINTS must match move_sim_ur5.py EXACTLY.
# Used for: (1) tracking_error computation, (2) speed_factor-scaled timing.
WAYPOINTS = [
    ([  0.00, -1.57,  0.00, -1.57,  0.00,  0.00],  2.0),
    ([  0.50, -1.20,  0.80, -1.80, -0.50,  0.00],  4.5),
    ([  0.80, -0.90,  1.10, -1.50, -0.80,  0.30],  7.0),
    ([  0.00, -0.80,  1.20, -1.40,  0.00,  0.00],  9.5),
    ([ -0.80, -0.90,  1.10, -1.50,  0.80, -0.30], 12.0),
    ([ -0.50, -1.20,  0.80, -1.80,  0.50,  0.00], 14.0),
    ([  0.00, -1.57,  0.00, -1.57,  0.00,  0.00], 16.0),
]

# Joint order required for UR5e (kinematic chain from base to end‑effector)
JOINT_NAMES_ORDER = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]

#get_target_position() linearly interpolates between waypoints to give the commanded joint angles at any time t_rel. This is needed for the tracking error formula.
def get_target_position(t_rel, speed_factor=1.0):
    """Linear interpolation between waypoints to get commanded joint angles at time t_rel."""
    times = [wp[1] * speed_factor for wp in WAYPOINTS]
    posns = [np.array(wp[0]) for wp in WAYPOINTS]
    if t_rel <= times[0]:  return posns[0].copy()
    if t_rel >= times[-1]: return posns[-1].copy()
    for i in range(len(times) - 1):
        if times[i] <= t_rel <= times[i + 1]:
            alpha = (t_rel - times[i]) / (times[i + 1] - times[i])
            return posns[i] * (1.0 - alpha) + posns[i + 1] * alpha
    return posns[-1].copy()

class HDF5Logger(Node):
    def __init__(self, args): #stores the collection parameters (payload, speed, etc.), computes the cycle duration based on the speed factor, and sets up empty buffers for the 5 datasets.
        super().__init__('hdf5_logger')

        self.payload      = args.payload
        self.speed        = args.speed
        self.n_cycles     = args.n_cycles
        self.label        = args.label
        self.output_dir   = args.output_dir
        self.fault_type = args.fault_type
        self.severity   = args.severity
        self.speed_factor = {100: 1.00, 75: 1.33, 50: 2.00}.get(args.speed, 1.0)
        self.cycle_dur    = 16.0 * self.speed_factor
        self.cycles_saved = 0
        # 5 per-cycle data buffers (cleared and refilled each cycle)
        self.joint_buf = []   # /joint_states
        self.imu_buf   = []   # /imu
        self.ft_buf    = []   # /ft_sensor
        # tracking_error and ee_pose are computed inside cb_joints and stored here:
        self.te_buf    = []   # tracking_error  (NOVEL contribution)
        self.ee_buf    = []   # ee_pose         (Dr Das: x,y,z,roll,pitch,yaw)

        self.collecting    = False
        self.cycle_start_t = None
        self.current_cycle = 0

        # Subscribe to all 3 sensor topics simultaneously:
        self.sub_j = self.create_subscription(JointState, '/joint_states', self.cb_joints, 100)
        self.sub_i = self.create_subscription(Imu,        '/imu',          self.cb_imu,    100)
        self.sub_f = self.create_subscription(Wrench,     '/ft_sensor',    self.cb_ft,     100)
        self.sub_sync = self.create_subscription(Float64, '/cycle_start_time', self.cb_cycle_sync, 1)
        self.sub_end = self.create_subscription(Bool, '/cycle_end', self.cb_cycle_end, 1)

        self.get_logger().info(
            f'Logger ready -- 45 channels: payload={self.payload}kg, '
            f'speed={self.speed}%, cycles={self.n_cycles}')

    def cb_cycle_sync(self, msg):
        """Called when trajectory script confirms robot has started moving."""
        if self.cycles_saved >= self.n_cycles:
            return

        # Clear all 5 buffers for a clean new cycle
        self.joint_buf = []
        self.imu_buf   = []
        self.ft_buf    = []
        self.te_buf    = []
        self.ee_buf    = []

        self.cycle_start_t = msg.data
        self.collecting    = True
        self.current_cycle += 1
        self.get_logger().info(
            f'Cycle {self.current_cycle}/{self.n_cycles} -- collecting (event-driven)')
    
    def cb_cycle_end(self, msg):
        """Called when trajectory script confirms robot has finished moving."""
        if not self.collecting:
            return
        self.collecting = False
        self.save_hdf5()
        self.cycles_saved += 1
        self.get_logger().info(
            f'Cycle {self.current_cycle}/{self.n_cycles} -- saved '
            f'({self.cycles_saved} of {self.n_cycles} complete)')

    def start_cycle(self): #clears buffers, records the start time, and increments the cycle counter.
        self.joint_buf = []; self.imu_buf = []; self.ft_buf = []
        self.te_buf    = []; self.ee_buf  = []
        self.collecting    = True
        self.cycle_start_t = self.get_clock().now().nanoseconds * 1e-9
        self.current_cycle += 1
        self.get_logger().info(f'Cycle {self.current_cycle}/{self.n_cycles} started')

    def stop_cycle(self): #triggers saving the HDF5 file.
        self.collecting = False
        self.save_hdf5()

    def cb_joints(self, msg):
        if not self.collecting: return
        now   = self.get_clock().now().nanoseconds * 1e-9
        t_rel = now - self.cycle_start_t

        # CRITICAL FIX: reorder joints by name, not by index
        # /joint_states publishes alphabetically -- we need kinematic order
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        
        try:
            actual = np.array([msg.position[name_to_idx[n]] for n in JOINT_NAMES_ORDER])
            vel    = np.array([msg.velocity[name_to_idx[n]] for n in JOINT_NAMES_ORDER])
            eff    = np.array([msg.effort[name_to_idx[n]]   for n in JOINT_NAMES_ORDER])
        except KeyError as e:
            self.get_logger().warn(f'Joint name not found: {e}. Skipping sample.')
            return

        # Now actual[0]=shoulder_pan, actual[1]=shoulder_lift, actual[2]=elbow
        target         = get_target_position(t_rel, self.speed_factor)
        tracking_error = target - actual    # now correct

        try:
            T   = _ROBOT.fkine(actual)
            pos = T.t
            rpy = T.rpy(unit='rad')
            ee_row = [now, pos[0], pos[1], pos[2], rpy[0], rpy[1], rpy[2]]
        except Exception:
            ee_row = [now, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.joint_buf.append({
            'time':           now,
            'positions':      actual.tolist(),
            'velocities':     vel.tolist(),
            'efforts':        eff.tolist(),
        })
        self.te_buf.append(tracking_error.tolist())
        self.ee_buf.append(ee_row)

    def cb_imu(self, msg):
        if not self.collecting: return
        now = self.get_clock().now().nanoseconds * 1e-9
        self.imu_buf.append({
            'time':             now,
            'orientation':     [msg.orientation.x, msg.orientation.y,
                                msg.orientation.z, msg.orientation.w],
            'angular_velocity':    [msg.angular_velocity.x,
                                    msg.angular_velocity.y,
                                    msg.angular_velocity.z],
            'linear_acceleration': [msg.linear_acceleration.x,
                                    msg.linear_acceleration.y,
                                    msg.linear_acceleration.z],
        })

    def cb_ft(self, msg):
        if not self.collecting: return
        now = self.get_clock().now().nanoseconds * 1e-9
        self.ft_buf.append({
            'time':   now,
            'force':  [msg.force.x,  msg.force.y,  msg.force.z],
            'torque': [msg.torque.x, msg.torque.y, msg.torque.z],
        })

    # This method is called after each cycle finishes.
    # It constructs the filename using the naming convention (label, payload, speed, trial number).
    def save_hdf5(self):
        if not self.joint_buf:
            self.get_logger().warn('Empty buffer -- cycle skipped'); return

        os.makedirs(self.output_dir, exist_ok=True)
        if self.fault_type != 'none':
            fname = (
                f"fault_{self.fault_type}"
                f"_payload{self.payload:.1f}"
                f"_speed{self.speed:03d}"
                f"_{self.severity}"
                f"_trial{self.current_cycle:03d}.h5"
                )
        else:
            fname = (
                f"{self.label}_payload{self.payload:.1f}"
                f"_speed{self.speed:03d}"
                f"_trial{self.current_cycle:03d}.h5"
                )
        
        fpath = os.path.join(self.output_dir, fname)

        with h5py.File(fpath, 'w') as hf:

            # File-level metadata:
            hf.attrs['label']      = self.label
            hf.attrs['payload_kg'] = self.payload
            hf.attrs['speed_pct']  = self.speed
            hf.attrs['cycle_num']  = self.current_cycle
            hf.attrs['timestamp']  = datetime.now().isoformat()
            hf.attrs['n_samples']  = len(self.joint_buf)
            hf.attrs['total_channels'] = 46
            hf.attrs['fault_type'] = self.fault_type
            hf.attrs['severity']   = self.severity

            # Dataset 1: Joint states (18 channels + time)
            js = np.array([
                [s['time']] + s['positions'] + s['velocities'] + s['efforts']
                for s in self.joint_buf
            ])
            ds = hf.create_dataset('joint_states', data=js, compression='gzip')
            ds.attrs['columns'] = [
                'time',
                'j0_pos','j1_pos','j2_pos','j3_pos','j4_pos','j5_pos',
                'j0_vel','j1_vel','j2_vel','j3_vel','j4_vel','j5_vel',
                'j0_eff','j1_eff','j2_eff','j3_eff','j4_eff','j5_eff',
            ]

            # Dataset 2: IMU (9 channels + time)
            if self.imu_buf:
                imu = np.array([
                    [s['time']] + s['orientation'] +
                    s['angular_velocity'] + s['linear_acceleration']
                    for s in self.imu_buf
                ])
                ds_i = hf.create_dataset('imu', data=imu, compression='gzip')
                ds_i.attrs['columns'] = [
                    'time','ori_x','ori_y','ori_z','ori_w',
                    'ang_vel_x','ang_vel_y','ang_vel_z',
                    'lin_acc_x','lin_acc_y','lin_acc_z',
                ]
                ds_i.attrs['frame_id'] = 'tool0'

            # Dataset 3: F/T sensor (6 channels + time)
            if self.ft_buf:
                ft = np.array([
                    [s['time']] + s['force'] + s['torque']
                    for s in self.ft_buf
                ])
                ds_f = hf.create_dataset('ft_sensor', data=ft, compression='gzip')
                ds_f.attrs['columns'] = ['time','Fx','Fy','Fz','Tx','Ty','Tz']
                ds_f.attrs['frame_id'] = 'wrist_3_joint'

            # Dataset 4: Tracking error (6 channels) -- NOVEL CONTRIBUTION
            te = np.array(self.te_buf)
            ds_te = hf.create_dataset('tracking_error', data=te, compression='gzip')
            ds_te.attrs['columns'] = ['te_j0','te_j1','te_j2','te_j3','te_j4','te_j5']
            ds_te.attrs['formula']  = 'te_j(t) = target_position_j(t) - actual_position_j(t)'

            # Dataset 5: End-effector pose via FK -- ADDED PER DR DAS
            ee = np.array(self.ee_buf)
            ds_ee = hf.create_dataset('ee_pose', data=ee, compression='gzip')
            ds_ee.attrs['columns'] = ['time','x_m','y_m','z_m',
                                         'roll_rad','pitch_rad','yaw_rad']
            ds_ee.attrs['description']     = 'End-effector Cartesian pose via Forward Kinematics'
            ds_ee.attrs['reference_frame'] = 'world'
            ds_ee.attrs['fk_library']      = 'roboticstoolbox-python rtb.models.UR5()'

        self.get_logger().info(f'Saved: {fname}  ({len(self.joint_buf)} samples, 45 channels)')
        # Clear all 5 buffers for next cycle:
        self.joint_buf=[]; self.imu_buf=[]; self.ft_buf=[]; self.te_buf=[]; self.ee_buf=[]

def main():
    
    parser = argparse.ArgumentParser(description='HDF5 data logger -- 45 channels (event-driven)')
    parser.add_argument('--payload',    type=float, required=True)
    parser.add_argument('--speed',      type=int,   required=True, choices=[50,75,100])
    parser.add_argument('--n-cycles',  type=int,   default=60)
    parser.add_argument('--label',     type=str,   default='normal')
    parser.add_argument('--output-dir',type=str,   default='../02_data/sim/')
    parser.add_argument('--fault-type',type=str,   default='none',
                        choices=['none','payload','friction','contact','drift'])
    parser.add_argument('--severity',   type=str,  default='none',
                    choices=['none', 'mild', 'moderate', 'severe',
                             'very_mild', 'mild_moderate', 'moderate_severe'])
    args = parser.parse_args()

    rclpy.init()
    node = HDF5Logger(args)

    print(f'\nEvent-driven logger ready.')
    print(f'Waiting for {args.n_cycles} cycle signals from move_sim_ur5.py...')
    print('Start move_sim_ur5.py in Terminal 4 now.\n')

    # Spin until the requested number of cycles have been saved
    while rclpy.ok() and node.cycles_saved < args.n_cycles:
        rclpy.spin_once(node, timeout_sec=0.01)

    print(f'\nCollection complete! {node.cycles_saved} files saved to {args.output_dir}')
    rclpy.shutdown()

if __name__ == '__main__':
    main()
