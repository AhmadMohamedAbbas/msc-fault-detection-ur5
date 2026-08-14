#!/usr/bin/env python3
# measure_cycle_time.py -- Measure actual robot cycle duration at any speed
# Run this BEFORE collecting at 75% or 50% speed
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import rtde_receive
import time
import json
import sys

ROBOT_IP = '192.168.1.100'
HOME_Q   = [0.00, -1.57, 0.00, -1.57, 0.00, 0.00]
THRESH   = 0.08

def is_at_home(q):
    return all(abs(q[i] - HOME_Q[i]) < THRESH for i in range(6))

def is_away(q):
    return any(abs(q[i] - HOME_Q[i]) > 0.10 for i in range(6))

speed = int(sys.argv[1]) if len(sys.argv) > 1 else 75
print(f"Measuring robot cycle at {speed}% Teach Pendant speed")
print(f"Make sure Teach Pendant is set to {speed}% and robot is running.")
print()

r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

# Wait for home
print("Waiting for home position...", end='', flush=True)
while True:
    q = r.getActualQ()
    if is_at_home(q):
        print(" HOME detected")
        break
    time.sleep(0.02)

# Wait for departure (start of motion)
print("Waiting for departure...", end='', flush=True)
while True:
    q = r.getActualQ()
    if is_away(q):
        t_depart = time.time()
        print(f" DEPARTED")
        break
    time.sleep(0.01)

# Wait for return to home (end of motion)
time.sleep(2.0)   # skip initial phase
print("Waiting for return to home...", end='', flush=True)
while True:
    q = r.getActualQ()
    if is_at_home(q):
        t_arrive = time.time()
        motion_time = t_arrive - t_depart
        print(f" HOME  →  motion time = {motion_time:.3f}s")
        break
    time.sleep(0.01)

# Now measure the full cycle (home to home)
print("Measuring full cycle (home dwell + motion + end pad)...")
print("Waiting for next departure...", end='', flush=True)
while True:
    q = r.getActualQ()
    if is_away(q):
        t_cycle_start = time.time()
        print(f" DEPARTED")
        break
    time.sleep(0.01)

time.sleep(2.0)
print("Waiting for next home arrival...", end='', flush=True)
while True:
    q = r.getActualQ()
    if is_at_home(q):
        t_cycle_end = time.time()
        full_cycle = t_cycle_end - t_cycle_start
        print(f" HOME")
        break
    time.sleep(0.01)

# Wait for next departure to measure dwell duration
print("Measuring home dwell...", end='', flush=True)
while True:
    q = r.getActualQ()
    if is_away(q):
        t_depart2 = time.time()
        home_dwell = t_depart2 - t_cycle_end
        print(f" DEPARTED  →  home dwell = {home_dwell:.3f}s")
        break
    time.sleep(0.01)

r.disconnect()

motion_only = full_cycle - home_dwell
total_cycle = home_dwell + motion_only

print()
print(f"=== RESULTS AT {speed}% SPEED ===")
print(f"  Home dwell:       {home_dwell:.3f}s  (expected 2.0s)")
print(f"  Motion time:      {motion_only:.3f}s  (assumed: {13.535*(100/speed):.3f}s)")
print(f"  Full cycle:       {total_cycle:.3f}s  (assumed: {2.0 + 13.535*(100/speed) + 0.465:.3f}s)")
print(f"  Difference:       {total_cycle - (2.0 + 13.535*(100/speed) + 0.465):+.3f}s vs formula")
print()

results = {
    'speed_pct': speed,
    'home_dwell_s': round(home_dwell, 3),
    'motion_time_s': round(motion_only, 3),
    'full_cycle_s': round(total_cycle, 3),
    'formula_cycle_s': round(2.0 + 13.535*(100/speed) + 0.465, 3),
}

fname = f'real_cycle_duration_speed{speed:03d}.json'
with open(fname, 'w') as f:
    json.dump(results, f, indent=2)
print(f"Saved to {fname}")
print()
print(f"ADD THIS TO log_to_hdf5_rtde.py:")
print(f"  MEASURED_CYCLE_DURATIONS[{speed}] = {total_cycle:.3f}")
