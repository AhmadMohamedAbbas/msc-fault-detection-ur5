import h5py
import numpy as np

fp = '/home/ahmad/Projects/msc-fault-detection-ur5/02_data/sim/normal_payload0.0_speed100_trial010.h5'
with h5py.File(fp, 'r') as f:
    js = f['joint_states'][:]
    print("First joint positions (should be home):")
    print(js[0, 1:7])   # j0_pos ... j5_pos
    print("Last joint positions (should be home):")
    print(js[-1, 1:7])
