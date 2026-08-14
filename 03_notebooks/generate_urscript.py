#!/usr/bin/env python3
# generate_urscript.py – Convert inspection_trajectory.json to URScript
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import json
import os

# Load the trajectory JSON
json_path = '/home/ahmad/Projects/msc-fault-detection-ur5/06_dissertation/inspection_trajectory.json'
with open(json_path, 'r') as f:
    traj = json.load(f)

# Define waypoints (using the same values as your simulation)
waypoints = [
    ([  0.00, -1.57,  0.00, -1.57,  0.00,  0.00], "WP0 home"),
    ([  0.50, -1.20,  0.80, -1.80, -0.50,  0.00], "WP1 left-front"),
    ([  0.80, -0.90,  1.10, -1.50, -0.80,  0.30], "WP2 forward-left"),
    ([  0.00, -0.80,  1.20, -1.40,  0.00,  0.00], "WP3 centre-top"),
    ([ -0.80, -0.90,  1.10, -1.50,  0.80, -0.30], "WP4 forward-right"),
    ([ -0.50, -1.20,  0.80, -1.80,  0.50,  0.00], "WP5 right-front"),
    ([  0.00, -1.57,  0.00, -1.57,  0.00,  0.00], "WP6 return home"),
]

# Build URScript content
lines = [
    "# MSc Fault Detection -- Inspection Trajectory",
    "# Ahmad Mohamed Abbas, University of Sunderland 2026",
    "# Run this programme on the Teach Pendant.",
    "# The RTDE logger on the laptop records data in parallel.",
    "",
    "def inspection_cycle():",
    "  # Speed and acceleration (start at 10% for first run):",
    "  v = 0.5   # joint speed (rad/s)  -- increase cautiously",
    "  a = 0.5   # acceleration (rad/s^2)",
    "",
    "  # Waypoints in joint space (radians):",
]

for q, name in waypoints:
    q_str = "[" + ",".join([f"{v:.4f}" for v in q]) + "]"
    lines.append(f"  movej({q_str}, a, v)  # {name}")

lines += [
    "",
    "end",
    "",
    "# Main: run in a loop -- operator presses Pause between cycles",
    "while True:",
    "  inspection_cycle()",
    "  sleep(2.0)  # pause at home for 2s between cycles",
]

# Save the URScript file
script_path = '/home/ahmad/Projects/msc-fault-detection-ur5/06_dissertation/inspection_trajectory.script'
with open(script_path, 'w') as f:
    f.write("\n".join(lines))

print(f"✅ URScript saved to: {script_path}")
print("\n📋 Next steps:")
print("  1. Copy this file to a USB drive.")
print("  2. On the Teach Pendant, go to Program → Load → select the .script file.")
print("  3. Run the programme and press Play.")
print("  4. Your RTDE logger will record data in parallel.")
