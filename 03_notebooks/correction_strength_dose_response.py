#!/usr/bin/env python3
# correction_strength_dose_response.py
# Blends raw and corrected effort features at 5 strengths.
# Tests cross-domain transfer for Random Forest at each strength.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Paths to raw and corrected feature matrices
RAW_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet")
CORRECTED_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

# Output paths
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/correction_strength_dose_response.csv")
OUTPUT_FIG = os.path.join(PROJECT_ROOT, "05_results/fig_correction_strength_dose_response.png")

# Shared classes (only these exist in real robot data)
SHARED_CLASSES = ['drift', 'none', 'payload']

# Blend strengths to test
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]

print("="*70)
print("CORRECTION STRENGTH DOSE-RESPONSE")
print("="*70)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("\n[1] Loading raw and corrected feature matrices...")

df_raw = pd.read_parquet(RAW_PATH)
df_corr = pd.read_parquet(CORRECTED_PATH)

# --- CRITICAL: Verify row alignment ---
assert len(df_raw) == len(df_corr), "Row count mismatch! Do not proceed."
print(f"   Raw data rows:      {len(df_raw)}")
print(f"   Corrected data rows: {len(df_corr)}")
print(f"   ✅ Row counts match!")

# Get feature columns (exclude metadata)
feature_cols = [c for c in df_raw.columns if c not in 
                ['label', 'fault_type', 'severity', 'source', 'source_file']]

# Identify effort features (the 48 scale-affected features)
effort_cols = [c for c in feature_cols if '_eff_' in c]
print(f"   Total features: {len(feature_cols)}")
print(f"   Effort features (blended): {len(effort_cols)}")

# Non-effort features (left unchanged)
non_effort_cols = [c for c in feature_cols if c not in effort_cols]
print(f"   Non-effort features (unchanged): {len(non_effort_cols)}")

# Get masks for sim and real (filtered to shared classes)
sim_mask = (df_raw['source'] == 'simulation_downsampled') & (df_raw['fault_type'].isin(SHARED_CLASSES))
real_mask = (df_raw['source'] == 'real_ur5_rtde') & (df_raw['fault_type'].isin(SHARED_CLASSES))

print(f"\n   Simulation (train): {sim_mask.sum()} windows")
print(f"   Real (test):        {real_mask.sum()} windows")
print(f"   Classes: {SHARED_CLASSES}")

# ------------------------------------------------------------
# 3. RUN DOSE-RESPONSE EXPERIMENT
# ------------------------------------------------------------
print("\n[2] Running transfer experiments at each blend strength...")

results = []

for alpha in ALPHAS:
    print(f"\n   Alpha = {alpha:.2f}:")
    
    # --- Step 1: Blend effort features ---
    # Start with raw features
    X_blend = df_raw[feature_cols].copy()
    
    # Blend only effort features
    raw_effort = df_raw[effort_cols].values
    corr_effort = df_corr[effort_cols].values
    blended_effort = (1 - alpha) * raw_effort + alpha * corr_effort
    
    X_blend[effort_cols] = blended_effort
    
    # --- Step 2: Split into sim and real ---
    X_sim = X_blend.loc[sim_mask].values
    y_sim = df_raw.loc[sim_mask, 'fault_type'].values
    X_real = X_blend.loc[real_mask].values
    y_real = df_raw.loc[real_mask, 'fault_type'].values
    
    # --- Step 3: Scale (fit on sim only) ---
    scaler = StandardScaler()
    X_sim_scaled = scaler.fit_transform(X_sim)
    X_real_scaled = scaler.transform(X_real)
    
    # --- Step 4: SMOTE (class imbalance) ---
    smote = SMOTE(random_state=42)
    X_sim_resampled, y_sim_resampled = smote.fit_resample(X_sim_scaled, y_sim)
    
    # --- Step 5: Train Random Forest ---
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_sim_resampled, y_sim_resampled)
    
    # --- Step 6: Evaluate on real robot ---
    y_pred = rf.predict(X_real_scaled)
    transfer_f1 = f1_score(y_real, y_pred, average='macro')
    
    print(f"      Transfer F1: {transfer_f1:.4f}")
    
    results.append({
        'alpha': alpha,
        'transfer_f1': transfer_f1
    })

# ------------------------------------------------------------
# 4. SAVE RESULTS
# ------------------------------------------------------------
print("\n[3] Saving results...")

df_results = pd.DataFrame(results)
df_results.to_csv(OUTPUT_CSV, index=False)
print(f"   ✅ Results saved to {OUTPUT_CSV}")

# ------------------------------------------------------------
# 5. PLOT DOSE-RESPONSE CURVE
# ------------------------------------------------------------
print("\n[4] Generating dose-response figure...")

fig, ax = plt.subplots(figsize=(8, 5))

# Plot with markers and line
ax.plot(df_results['alpha'], df_results['transfer_f1'], 
        marker='o', markersize=10, color='#1A6EBF', linewidth=2.5)

# Add value labels on points
for _, row in df_results.iterrows():
    ax.annotate(f'{row["transfer_f1"]:.4f}', 
                (row['alpha'], row['transfer_f1']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=9)

# Formatting
ax.set_xlabel('Correction Strength (α)', fontsize=12)
ax.set_ylabel('Cross-Domain Transfer Macro F1', fontsize=12)
ax.set_title('Correction Strength Dose-Response\n(Random Forest, 3 shared classes)', fontsize=13)
ax.set_xticks(ALPHAS)
ax.set_xlim(-0.05, 1.05)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=200)
print(f"   ✅ Figure saved to {OUTPUT_FIG}")

# ------------------------------------------------------------
# 6. PRINT SUMMARY
# ------------------------------------------------------------
print("\n" + "="*70)
print("RESULTS SUMMARY")
print("="*70)

print("\nAlpha  Transfer F1")
print("-"*25)
for _, row in df_results.iterrows():
    print(f"{row['alpha']:.2f}    {row['transfer_f1']:.4f}")

# Calculate improvement
improvement = df_results[df_results['alpha'] == 1.0]['transfer_f1'].values[0] - \
              df_results[df_results['alpha'] == 0.0]['transfer_f1'].values[0]

print(f"\nTotal improvement (α=0 → α=1): +{improvement:.4f}")

# Check monotonicity
is_monotonic = all(df_results['transfer_f1'].iloc[i] <= df_results['transfer_f1'].iloc[i+1] 
                   for i in range(len(df_results)-1))
print(f"\nMonotonic increase: {'✅ Yes' if is_monotonic else '⚠️ No'}")

print("\n" + "="*70)
print("✅ TASK 3 COMPLETE")
print("="*70)
