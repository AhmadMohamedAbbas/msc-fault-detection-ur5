#!/usr/bin/env python3
# check_raw_effort_values.py -- same comparison but on RAW effort values, not
# percentages, to rule out the near-zero-baseline artifact at j0/j5
import pandas as pd

df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet')
new_df = pd.read_parquet('02_data/combined/features/new_sim_payload_severities_144.parquet')
effort_cols = ['j0_eff_rms','j1_eff_rms','j2_eff_rms','j3_eff_rms','j4_eff_rms','j5_eff_rms']

real_none    = df[(df['source']=='real_ur5_rtde') & (df['fault_type']=='none')][effort_cols].mean()
real_payload = df[(df['source']=='real_ur5_rtde') & (df['fault_type']=='payload')][effort_cols].mean()
sim_none     = df[(df['source']=='simulation_downsampled') & (df['fault_type']=='none')][effort_cols].mean()
sim_1kg      = new_df[new_df['added_mass_kg']==1.0][effort_cols].mean()

comparison = pd.DataFrame({
    'real_none': real_none, 'real_payload': real_payload, 'real_abs_change': real_payload - real_none,
    'sim_none': sim_none, 'sim_1kg': sim_1kg, 'sim_abs_change': sim_1kg - sim_none,
})
print(comparison.round(4))
