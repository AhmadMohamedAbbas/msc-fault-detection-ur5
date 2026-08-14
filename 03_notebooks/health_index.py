#!/usr/bin/env python3
# health_index.py
# Compute Health Index HI(t) = P(normal | x_t) using the flagship ensemble model.
# Plot degradation curves for all fault types across severities.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import joblib
import os
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Data paths
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")

# Model paths
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
CNN_MODEL_DIR = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds")

# Output paths
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/health_index")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD FLAGSHIP ENSEMBLE MODEL
# ------------------------------------------------------------
print("\n[1] Loading flagship ensemble model...")

# Load XGBoost
xgb_model = joblib.load(XGB_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Load label map
label_map = joblib.load(LABEL_MAP_PATH)
class_names = list(label_map.keys())
print(f"   Classes: {class_names}")
print(f"   'none' class index: {label_map['none']}")

# Load all CNN-LSTM models (10 seeds)
print("   Loading CNN-LSTM models (10 seeds)...")
cnn_models = []
for seed in range(10):
    model_path = os.path.join(CNN_MODEL_DIR, f"cnn_lstm_seed_{seed}.pt")
    if os.path.exists(model_path):
        model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        cnn_models.append(model)
print(f"   Loaded {len(cnn_models)} CNN-LSTM models")

def get_ensemble_proba(X_test, X_seq_test, X_fus_test):
    """Get ensemble probabilities for a set of windows."""
    # XGBoost probabilities
    X_test_scaled = scaler.transform(X_test)
    xgb_proba = xgb_model.predict_proba(X_test_scaled)
    
    # CNN-LSTM probabilities (average across seeds)
    cnn_probs = []
    for model in cnn_models:
        all_probs = []
        with torch.no_grad():
            for i in range(0, len(X_seq_test), 128):
                batch_seq = torch.tensor(X_seq_test[i:i+128], dtype=torch.float32).to(DEVICE)
                batch_fus = torch.tensor(X_fus_test[i:i+128], dtype=torch.float32).to(DEVICE)
                out = model(batch_seq, batch_fus)
                probs = torch.softmax(out, dim=1).cpu().numpy()
                all_probs.append(probs)
        cnn_probs.append(np.vstack(all_probs))
    
    cnn_avg = np.mean(cnn_probs, axis=0)
    
    # Align class order
    xgb_classes = sorted(label_map.keys())
    cnn_order = [label_map[cls] for cls in xgb_classes]
    cnn_avg_reordered = cnn_avg[:, cnn_order]
    
    # Ensemble: average
    ensemble_proba = 0.5 * xgb_proba + 0.5 * cnn_avg_reordered
    return ensemble_proba

# ------------------------------------------------------------
# 3. GET FULL TEST CYCLES
# ------------------------------------------------------------
print("\n[2] Loading full test cycles...")

# Load feature matrix
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]

# Get all cycles (group by source_file)
cycles = df.groupby('source_file')
print(f"   Total cycles: {len(cycles)}")

# Identify representative cycles for each fault type and severity
# We'll use simulation data (which has all fault types)
sim_cycles = cycles.filter(lambda g: g['source'].iloc[0] == 'simulation_downsampled')

# Sample cycles
sample_cycles = {}
fault_types = ['none', 'payload', 'friction', 'contact', 'drift']
severities = ['mild', 'moderate', 'severe']

# Get one cycle per fault type per severity
for fault in fault_types:
    for sev in severities:
        if fault == 'none':
            mask = (sim_cycles['fault_type'] == 'none')
        else:
            mask = (sim_cycles['fault_type'] == fault) & (sim_cycles['severity'] == sev)
        
        matching = sim_cycles[mask]
        if len(matching) > 0:
            sample_cycles[f"{fault}_{sev}"] = matching.iloc[0]['source_file']
            print(f"   {fault}_{sev}: {matching.iloc[0]['source_file']}")

# ------------------------------------------------------------
# 4. COMPUTE HI FOR EACH CYCLE
# ------------------------------------------------------------
print("\n[3] Computing Health Index for each cycle...")

hi_results = {}
cycle_data = {}

for cycle_name, cycle_file in sample_cycles.items():
    print(f"   Processing: {cycle_name}")
    
    # Get cycle data
    cycle_df = df[df['source_file'] == cycle_file]
    indices = cycle_df.index.values
    X_cycle = cycle_df[feature_cols].values
    y_cycle = cycle_df['fault_type'].values
    severity = cycle_df['severity'].iloc[0] if 'none' not in cycle_name else 'healthy'
    
    # Get sequences for these indices
    seq_data = np.load(SEQ_PATH, allow_pickle=True)
    X_seq_all = seq_data['X_seq']
    X_seq_cycle = X_seq_all[indices]
    
    # Fusion features
    te_start, te_end = 96, 126
    X_fus_cycle = X_cycle[:, te_start:te_end]
    
    # Get ensemble probabilities
    ensemble_proba = get_ensemble_proba(X_cycle, X_seq_cycle, X_fus_cycle)
    
    # Health Index = probability of 'none' class
    none_idx = label_map['none']
    hi = ensemble_proba[:, none_idx]
    
    hi_results[cycle_name] = hi
    cycle_data[cycle_name] = {
        'hi': hi,
        'fault_type': fault_types[0] if 'none' in cycle_name else cycle_name.split('_')[0],
        'severity': severity,
        'length': len(hi)
    }

# ------------------------------------------------------------
# 5. PLOT HEALTH INDEX CURVES
# ------------------------------------------------------------
print("\n[4] Generating Health Index plots...")

# Create subplots for each fault type
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

fault_types_order = ['none', 'payload', 'friction', 'contact', 'drift', 'payload_severity']

for idx, fault in enumerate(['none', 'payload', 'friction', 'contact', 'drift']):
    ax = axes[idx]
    
    # Get cycles for this fault type
    fault_cycles = {k: v for k, v in cycle_data.items() if v['fault_type'] == fault}
    
    # Plot healthy baseline first (for reference)
    if 'none_healthy' in cycle_data:
        healthy_hi = cycle_data['none_healthy']['hi']
        ax.plot(healthy_hi, 'k--', alpha=0.5, label='Healthy baseline', linewidth=1.5)
    
    # Plot each severity
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    sev_labels = {'mild': 'Mild', 'moderate': 'Moderate', 'severe': 'Severe'}
    color_idx = 0
    
    for sev in ['mild', 'moderate', 'severe']:
        key = f"{fault}_{sev}"
        if key in cycle_data:
            hi = cycle_data[key]['hi']
            time = np.arange(len(hi))
            ax.plot(time, hi, color=colors[color_idx], 
                    label=f"{sev_labels[sev]}", linewidth=2)
            color_idx += 1
    
    ax.set_xlabel('Time Step (Window Index)', fontsize=11)
    ax.set_ylabel('Health Index HI(t)', fontsize=11)
    ax.set_title(f'{fault.capitalize()} Fault', fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)

# Special plot: Payload severity comparison (sim vs real)
ax = axes[5]
ax.set_title('Payload Fault: Severity Comparison', fontsize=12)

# Plot healthy baseline
if 'none_healthy' in cycle_data:
    healthy_hi = cycle_data['none_healthy']['hi']
    ax.plot(healthy_hi, 'k--', alpha=0.5, label='Healthy', linewidth=1.5)

# Payload severities (simulated)
sev_colors = ['#A23B72', '#F18F01', '#2E86AB']
sev_labels = ['Mild (3.0 kg)', 'Moderate (6.0 kg)', 'Severe (9.0 kg)']
for i, sev in enumerate(['mild', 'moderate', 'severe']):
    key = f"payload_{sev}"
    if key in cycle_data:
        hi = cycle_data[key]['hi']
        ax.plot(hi, color=sev_colors[i], label=sev_labels[i], linewidth=2)

# Note: Add real robot payload if available
# If you have real robot payload data, uncomment:
# real_payload_path = 'path/to/real_payload_cycle.h5'
# if os.path.exists(real_payload_path):
#     hi_real = load_real_payload_hi(real_payload_path)
#     ax.plot(hi_real, 'r--', label='Real (0.81 kg)', linewidth=2)

ax.set_xlabel('Time Step (Window Index)', fontsize=11)
ax.set_ylabel('Health Index HI(t)', fontsize=11)
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig_health_index_curves.png'), dpi=200)
print(f"   ✅ Health Index curves saved to {OUTPUT_DIR}/fig_health_index_curves.png")

# ------------------------------------------------------------
# 6. PLOT PAYLOAD SEVERITY-DEPENDENCE (HIGHLIGHT)
# ------------------------------------------------------------
print("\n[5] Generating payload severity-dependence plot...")

fig, ax = plt.subplots(figsize=(10, 6))

# Plot healthy baseline
if 'none_healthy' in cycle_data:
    healthy_hi = cycle_data['none_healthy']['hi']
    ax.plot(healthy_hi, 'k--', alpha=0.5, label='Healthy', linewidth=2)

# Payload severities (simulated)
sev_colors = ['#2E86AB', '#F18F01', '#A23B72']
sev_labels_sim = ['Mild (3.0 kg)', 'Moderate (6.0 kg)', 'Severe (9.0 kg)']
for i, sev in enumerate(['mild', 'moderate', 'severe']):
    key = f"payload_{sev}"
    if key in cycle_data:
        hi = cycle_data[key]['hi']
        ax.plot(hi, color=sev_colors[i], label=sev_labels_sim[i], linewidth=2.5)

# Add real robot payload if available
# real_payload_path = os.path.join(PROJECT_ROOT, "05_results/real_payload_hi.npy")
# if os.path.exists(real_payload_path):
#     hi_real = np.load(real_payload_path)
#     ax.plot(hi_real, 'r--', label='Real (0.81 kg, mild)', linewidth=2.5)

ax.set_xlabel('Time Step (Window Index)', fontsize=12)
ax.set_ylabel('Health Index HI(t)', fontsize=12)
ax.set_title('Payload Fault: Severity-Dependence of Health Index Degradation', fontsize=13)
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig_payload_severity_dependence.png'), dpi=200)
print(f"   ✅ Payload severity plot saved to {OUTPUT_DIR}/fig_payload_severity_dependence.png")

# ------------------------------------------------------------
# 7. SAVE HI DATA
# ------------------------------------------------------------
print("\n[6] Saving HI data...")

# Save individual HI sequences
for cycle_name, data in cycle_data.items():
    np.save(os.path.join(OUTPUT_DIR, f'hi_{cycle_name}.npy'), data['hi'])

# Create summary table
summary_data = []
for cycle_name, data in cycle_data.items():
    summary_data.append({
        'cycle': cycle_name,
        'fault_type': data['fault_type'],
        'severity': data['severity'],
        'length': data['length'],
        'min_hi': data['hi'].min(),
        'mean_hi': data['hi'].mean(),
        'final_hi': data['hi'][-1] if len(data['hi']) > 0 else None
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(os.path.join(OUTPUT_DIR, 'health_index_summary.csv'), index=False)
print(f"   ✅ Summary saved to {OUTPUT_DIR}/health_index_summary.csv")

print("\n" + "="*70)
print("✅ HEALTH INDEX COMPUTATION COMPLETE")
print("="*70)
