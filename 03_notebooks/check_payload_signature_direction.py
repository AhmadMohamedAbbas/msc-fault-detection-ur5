#!/usr/bin/env python3
# check_payload_signature_direction.py -- compares the DIRECTION of joint-effort
# change (not just magnitude) between real and simulated payload conditions,
# to test whether the two domains' payload faults are even the same phenomenon.
import pandas as pd
import numpy as np

df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet')
new_df = pd.read_parquet('02_data/combined/features/new_sim_payload_severities_144.parquet')

effort_cols = ['j0_eff_rms','j1_eff_rms','j2_eff_rms','j3_eff_rms','j4_eff_rms','j5_eff_rms']

# Real: baseline (none) vs payload (0.81 kg) -- % change per joint
real_none = df[(df['source']=='real_ur5_rtde') & (df['fault_type']=='none')][effort_cols].mean()
real_payload = df[(df['source']=='real_ur5_rtde') & (df['fault_type']=='payload')][effort_cols].mean()
real_pct_change = (real_payload - real_none) / real_none * 100

# Simulated: baseline (none) vs the CLOSEST severity (1.0 kg) -- % change per joint
sim_none = df[(df['source']=='simulation_downsampled') & (df['fault_type']=='none')][effort_cols].mean()
sim_payload_1kg = new_df[new_df['added_mass_kg']==1.0][effort_cols].mean()
sim_pct_change = (sim_payload_1kg - sim_none) / sim_none * 100

comparison = pd.DataFrame({'real_%_change': real_pct_change, 'sim_1kg_%_change': sim_pct_change})
comparison['same_direction'] = np.sign(comparison['real_%_change']) == np.sign(comparison['sim_1kg_%_change'])
print(comparison)
print(f"\nJoints with matching direction: {comparison['same_direction'].sum()}/6")
