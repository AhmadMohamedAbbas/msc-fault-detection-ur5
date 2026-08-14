#!/usr/bin/env python3
# corrected_dose_response.py – Cross‑domain dose‑response curve
# For each severity, train on simulation data from that severity only,
# then test on real 0.81 kg payload data.
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

# --- 1. Load data ---
# New severities (1.0, 1.8, 2.6 kg)
new_df = pd.read_parquet('02_data/combined/features/new_sim_payload_severities_144.parquet')

# Original combined matrix (contains 3.0 kg mild)
orig_df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet')

# --- 2. Feature columns (exclude all metadata) ---
meta_cols = ['label', 'fault_type', 'severity', 'source', 'source_file', 'added_mass_kg']
feature_cols = [c for c in new_df.columns if c not in meta_cols]
print(f"Using {len(feature_cols)} feature columns")

# --- 3. Real target data: 0.81 kg payload from real robot ---
# In the real dataset, the 0.81 kg payload is the only payload fault collected.
# It is labelled as 'payload' in the real data.
real_payload = orig_df[(orig_df['source'] == 'real_ur5_rtde') & (orig_df['fault_type'] == 'payload')]
print(f"Real payload samples: {len(real_payload)}")

if len(real_payload) == 0:
    print("ERROR: No real payload samples found.")
    exit(1)

X_real = real_payload[feature_cols].values
y_real = np.ones(len(X_real))  # all positive (payload)

# Also need some real normal samples to balance the test set
real_normal = orig_df[(orig_df['source'] == 'real_ur5_rtde') & (orig_df['fault_type'] == 'none')]
X_real_norm = real_normal[feature_cols].values
y_real_norm = np.zeros(len(real_normal))

# Combine real test set (payload + normal)
X_test_real = np.vstack([X_real, X_real_norm])
y_test_real = np.hstack([y_real, y_real_norm])
print(f"Real test set: {len(X_test_real)} samples ({np.sum(y_test_real)} payload, {len(y_test_real)-np.sum(y_test_real)} normal)")

# --- 4. Define severities to evaluate ---
# New severities
new_severities = new_df['severity'].unique()
severity_to_mass = {
    'very_mild': 1.0,
    'mild_moderate': 1.8,
    'moderate_severe': 2.6,
    'mild': 3.0,  # from original data
}

results = []

# --- 5. For each severity, train on sim data from that severity only ---
for sev in ['very_mild', 'mild_moderate', 'moderate_severe', 'mild']:
    if sev == 'mild':
        # 3.0 kg mild from original combined matrix
        sim_payload = orig_df[(orig_df['source'] == 'simulation_downsampled') &
                              (orig_df['fault_type'] == 'payload') &
                              (orig_df['severity'] == 'mild')]
        mass = 3.0
    else:
        # New severities
        sim_payload = new_df[new_df['severity'] == sev]
        mass = severity_to_mass[sev]
    
    print(f"\n=== Severity: {sev} (mass {mass} kg) ===")
    print(f"Simulation payload samples: {len(sim_payload)}")
    
    if len(sim_payload) == 0:
        print(f"  WARNING: No simulation data for {sev}. Skipping.")
        continue
    
    # Sample normal (none) simulation data to balance training
    sim_normal = orig_df[(orig_df['source'] == 'simulation_downsampled') &
                         (orig_df['fault_type'] == 'none')]
    sim_normal_sample = sim_normal.sample(n=min(len(sim_payload), len(sim_normal)), random_state=42)
    
    X_sim = np.vstack([sim_payload[feature_cols].values, sim_normal_sample[feature_cols].values])
    y_sim = np.hstack([np.ones(len(sim_payload)), np.zeros(len(sim_normal_sample))])
    
    print(f"Training set: {len(X_sim)} samples ({np.sum(y_sim)} payload, {len(y_sim)-np.sum(y_sim)} normal)")
    
    # Train Random Forest with SMOTE
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_sim, y_sim)
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    
    # Evaluate on real test set (0.81 kg payload + normal)
    y_pred = rf.predict(X_test_real)
    recall = recall_score(y_test_real, y_pred)
    
    print(f"  Cross-domain recall on real 0.81 kg payload: {recall:.3f}")
    results.append({'severity': sev, 'mass_kg': mass, 'recall': recall})

# --- 6. Plot the corrected dose-response curve ---
df_results = pd.DataFrame(results)
print("\n=== Corrected Dose-Response Results ===")
print(df_results)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(df_results['mass_kg'], df_results['recall'], marker='o', color='#1A6EBF',
        markersize=10, linewidth=2, label='Cross-domain recall (train sim, test real)')

# Add a horizontal line at recall=0 for reference
ax.axhline(0, color='#EF4444', linestyle='--', alpha=0.5, label='Baseline (no detection)')

ax.set_xlabel('Simulated payload mass used for training (kg)', fontsize=12)
ax.set_ylabel('Recall on real 0.81 kg payload', fontsize=12)
ax.set_title('Cross-domain dose-response: does training severity affect real transfer?', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0.5, 3.5)
ax.set_ylim(-0.05, 1.05)

plt.tight_layout()
plt.savefig('05_results/fig_cross_domain_dose_response.png', dpi=200)
print("Saved: 05_results/fig_cross_domain_dose_response.png")
