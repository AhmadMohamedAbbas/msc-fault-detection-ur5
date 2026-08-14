#!/usr/bin/env python3
# extract_new_sim_payload_features.py – Extract 144 features from new simulation payload severities
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import h5py
import pandas as pd
import numpy as np
import glob
import os
import re

# --- Import your existing feature extraction function ---
# This reuses the exact same function from your combined feature extraction
# to ensure consistency.
import sys
sys.path.insert(0, os.path.dirname(__file__))
from extract_features_combined import extract_features_144

# --- Configuration ---
SIM_DIR = '02_data/sim/'
OUT_PATH = '02_data/combined/features/new_sim_payload_severities_144.parquet'
WINDOW_SIZE = 125
STRIDE = 25

# --- Find the new files ---
patterns = [
    'fault_payload_payload1.0_speed100_very_mild_trial*.h5',
    'fault_payload_payload1.8_speed100_mild_moderate_trial*.h5',
    'fault_payload_payload2.6_speed100_moderate_severe_trial*.h5',
]

files = []
for pattern in patterns:
    files.extend(glob.glob(os.path.join(SIM_DIR, pattern)))

print(f"Found {len(files)} new simulation payload files")

if len(files) == 0:
    print("ERROR: No new simulation payload files found. Check the file patterns and SIM_DIR.")
    exit(1)

# --- Extract features ---
all_features = []
for fp in files:
    with h5py.File(fp, 'r') as f:
        js = f['joint_states'][:]
        te = f['tracking_error'][:]
        ee = f['ee_pose'][:]
        fault_type = str(f.attrs.get('fault_type', 'payload'))
        severity = str(f.attrs.get('severity', 'unknown'))
        source = str(f.attrs.get('data_source', 'simulation_downsampled'))
        
        # Extract added mass from filename
        mass_match = re.search(r'payload(\d+\.\d+)', fp)
        added_mass = float(mass_match.group(1)) if mass_match else 0.0
    
    n = min(js.shape[0], te.shape[0], ee.shape[0])
    
    for start in range(0, n - WINDOW_SIZE, STRIDE):
        end = start + WINDOW_SIZE
        feats = extract_features_144(
            js[start:end],
            te[start:end],
            ee[start:end]
        )
        feats['fault_type'] = fault_type
        feats['severity'] = severity
        feats['source'] = source
        feats['added_mass_kg'] = added_mass
        feats['source_file'] = fp
        all_features.append(feats)

df = pd.DataFrame(all_features)
df.to_parquet(OUT_PATH, index=False)
print(f"Saved {len(df)} windows to {OUT_PATH}")

# --- Quick summary ---
print("\nFeature matrix summary:")
print(f"  Shape: {df.shape}")
print(f"  Unique masses: {sorted(df['added_mass_kg'].unique())}")
print(f"  Severities: {df['severity'].unique()}")
