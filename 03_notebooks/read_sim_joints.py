#!/usr/bin/env python3
# read_sim_joints.py
# Reads joint states from the simulated UR5 in Gazebo via ROS2
# Ahmad Mohamed Abbas — MSc Fault Detection Project 2026

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import csv
from datetime import datetime

class JointLogger(Node):
    def __init__(self):
        super().__init__('joint_logger')
        self.sub = self.create_subscription(
            JointState, '/joint_states',
            self.callback, 10)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.f = open(f'sim_joints_{timestamp}.csv', 'w', newline='')
        self.writer = csv.writer(self.f)
        self.writer.writerow(['time',
            'j0_pos','j1_pos','j2_pos','j3_pos','j4_pos','j5_pos',
            'j0_vel','j1_vel','j2_vel','j3_vel','j4_vel','j5_vel',
            'j0_eff','j1_eff','j2_eff','j3_eff','j4_eff','j5_eff'])
        self.count = 0
        self.get_logger().info('Logging joint states from simulated UR5...')

    def callback(self, msg):
        row = [self.get_clock().now().nanoseconds]
        row += list(msg.position)   # joint positions (rad)
        row += list(msg.velocity)   # joint velocities (rad/s)
        row += list(msg.effort)     # joint torques/efforts (Nm)
        self.writer.writerow(row)
        self.count += 1
        if self.count % 100 == 0:
            self.get_logger().info(f'Logged {self.count} samples')

def main():
    rclpy.init()
    node = JointLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'Saved {node.count} samples. Stopping.')
    node.f.close()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
