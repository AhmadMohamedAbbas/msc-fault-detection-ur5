#!/usr/bin/env python3
# move_sim_ur5.py — Version 2 (Week 3 — Full Inspection Trajectory)
# Usage: python3 move_sim_ur5.py [n_cycles]  (default: 1)
# Ahmad Mohamed Abbas — MSc Fault Detection Project 2026

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from std_msgs.msg import Float64
import json, sys
import argparse
import time
from std_msgs.msg import Float64, Bool

JOINT_NAMES = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
]
WAYPOINTS = [                                                # [positions],  time_s
    ([ 0.00, -1.57,  0.00, -1.57,  0.00,  0.00],  2.0),  # WP0 home
    ([ 0.50, -1.20,  0.80, -1.80, -0.50,  0.00],  4.5),  # WP1 left-front
    ([ 0.80, -0.90,  1.10, -1.50, -0.80,  0.30],  7.0),  # WP2 forward-left
    ([ 0.00, -0.80,  1.20, -1.40,  0.00,  0.00],  9.5),  # WP3 centre-top
    ([-0.80, -0.90,  1.10, -1.50,  0.80, -0.30], 12.0),  # WP4 forward-right
    ([-0.50, -1.20,  0.80, -1.80,  0.50,  0.00], 14.0),  # WP5 right-front
    ([ 0.00, -1.57,  0.00, -1.57,  0.00,  0.00], 16.0),  # WP6 return home
]
WP_LABELS = ['home','left_front','forward_left','centre_top',
             'forward_right','right_front','return_home']

class InspectionClient(Node):
    def __init__(self):
        super().__init__('inspection_trajectory_client')
        self._ac = ActionClient(self, FollowJointTrajectory,
            '/joint_trajectory_controller/follow_joint_trajectory')
        self.sync_pub = self.create_publisher(Float64, '/cycle_start_time', 1)
        self.end_pub  = self.create_publisher(Bool,    '/cycle_end',        1)
        self.get_logger().info('Waiting for trajectory controller...')
        self._ac.wait_for_server()
        self.get_logger().info('Controller ready.')

    def send_cycle(self, i, total, speed_factor=1.0):
        # Build the goal exactly as before (do not change waypoints or timing)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        for positions, t_sec in WAYPOINTS:
            pt = JointTrajectoryPoint()
            pt.positions     = positions
            pt.velocities    = [0.0] * 6
            pt.accelerations = [0.0] * 6
            t = t_sec * speed_factor
            pt.time_from_start = Duration(
                sec=int(t), nanosec=int((t % 1) * 1_000_000_000))
            goal.trajectory.points.append(pt)

        # STEP 1: Send the goal to the action server
        future = self._ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()

        # STEP 2: Goal accepted – robot is about to move.
        # Publish the exact timestamp here (not before sending the goal).
        sync_msg = Float64()
        sync_msg.data = self.get_clock().now().nanoseconds * 1e-9
        self.sync_pub.publish(sync_msg)
        self.get_logger().info(f'Cycle {i}/{total} -- sync published, robot moving')

        # STEP 3: Wait for the trajectory to finish
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        # STEP 4: Trajectory complete – tell the logger to stop and save
        end_msg = Bool()
        end_msg.data = True
        self.end_pub.publish(end_msg)
        self.get_logger().info(f'Cycle {i}/{total} -- end signal published')

def save_json():
    data = {
        "description": "UR5 inspection trajectory — 6 waypoints, 16s cycle",
        "generated_week": "Week 3",
        "joint_names": JOINT_NAMES,
        "cycle_duration_s": 16.0,
        "waypoints": [
            {"label": lbl, "positions_rad": pos, "time_from_start_s": t}
            for (pos, t), lbl in zip(WAYPOINTS, WP_LABELS)
        ]
    }
    path = '/home/ahmad/Projects/msc-fault-detection-ur5/06_dissertation/inspection_trajectory.json'
    with open(path, 'w') as f: json.dump(data, f, indent=2)
    print(f'Saved {path}')

def main():
    parser = argparse.ArgumentParser(description='Send inspection trajectory to simulated UR5')
    parser.add_argument('--cycles',       type=int,   default=1,
                        help='Number of trajectory cycles to run')
    parser.add_argument('--speed-factor', type=float, default=1.0,
                        help='Timestamp scaling: 1.0=100%%, 1.33=75%%, 2.0=50%%')
    args = parser.parse_args()

    rclpy.init()
    node = InspectionClient()
    for i in range(1, args.cycles + 1):
        node.send_cycle(i, args.cycles, speed_factor=args.speed_factor)
        time.sleep(0.5)   # <-- add this line to stabilise robot between cycles
    save_json()
    rclpy.shutdown()

if __name__ == '__main__': main()
