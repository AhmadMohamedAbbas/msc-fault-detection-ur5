#!/usr/bin/env python3
# rul_naive_baseline_comparison.py
# Compare LSTM RUL performance against naive baselines.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import os
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
HI_DIR = os.path.join(PROJECT_ROOT, "05_results/health_index")

# ------------------------------------------------------------
# 1. LOAD HI DATA (EXACTLY AS IN rul_regression_synthetic.py)
# ------------------------------------------------------------
print("="*70)
print("RUL NAIVE BASELINE COMPARISON")
print("="*70)

print("\n[1] Loading Health Index data...")

# Load all HI sequences
hi_files = [f for f in os.listdir(HI_DIR) if f.startswith('hi_') and f.endswith('.npy')]
hi_data = {}

for f in hi_files:
    parts = f.replace('hi_', '').replace('.npy', '').split('_')
    if len(parts) >= 2:
        fault = parts[0]
        severity = parts[1] if parts[1] in ['mild', 'moderate', 'severe'] else 'none'
    else:
        fault, severity = 'none', 'none'
    hi_data[(fault, severity)] = np.load(os.path.join(HI_DIR, f))

print(f"   Loaded {len(hi_data)} HI sequences")

# ------------------------------------------------------------
# 2. BUILD SYNTHETIC DEGRADATION TRAJECTORIES
# ------------------------------------------------------------
print("\n[2] Building synthetic degradation trajectories...")

# Same as rul_regression_synthetic.py
healthy_hi = hi_data.get(('none', 'none'), np.array([]))
trajectories = {}

for fault in ['payload', 'friction', 'contact', 'drift']:
    traj_hi = list(healthy_hi)
    faulty_hi = []
    for sev in ['mild', 'moderate', 'severe']:
        if (fault, sev) in hi_data:
            faulty_hi.extend(list(hi_data[(fault, sev)]))
    
    if len(faulty_hi) > 0:
        traj_hi.extend(faulty_hi)
        traj_hi = np.array(traj_hi)
        rul = np.zeros(len(traj_hi))
        rul[:len(healthy_hi)] = 1.0
        rul[len(healthy_hi):] = np.linspace(1.0, 0.0, len(faulty_hi))
        trajectories[fault] = {'hi': traj_hi, 'rul': rul}

print(f"   Built {len(trajectories)} trajectories")

# ------------------------------------------------------------
# 3. SPLIT BY TRAJECTORY (Leakage-safe, same as LSTM)
# ------------------------------------------------------------
train_faults = ['payload', 'friction', 'contact']
test_faults = ['drift']
seq_length = 20  # Same as LSTM

print(f"\n[3] Splitting by trajectory (leakage-safe)...")
print(f"   Train faults: {train_faults}")
print(f"   Test faults:  {test_faults}")

def create_sequences(data_dict, faults, seq_length=20):
    """Create sequences for baseline comparison."""
    X_last_hi = []   # Just the most recent HI value (for linear regression)
    y = []           # RUL target
    for fault in faults:
        hi = data_dict[fault]['hi']
        rul = data_dict[fault]['rul']
        for t in range(seq_length, len(hi)):
            X_last_hi.append(hi[t-1])  # Most recent HI value
            y.append(rul[t])
    return np.array(X_last_hi), np.array(y)

X_last_train, y_train = create_sequences(trajectories, train_faults, seq_length)
X_last_test, y_test = create_sequences(trajectories, test_faults, seq_length)

print(f"   Train sequences: {len(y_train)}")
print(f"   Test sequences:  {len(y_test)}")

# ------------------------------------------------------------
# 4. BASELINE A: Constant / Mean Prediction
# ------------------------------------------------------------
print("\n[4] Baseline A: Constant (mean RUL prediction)...")
mean_rul = y_train.mean()
pred_constant = np.full_like(y_test, fill_value=mean_rul)
rmse_constant = np.sqrt(mean_squared_error(y_test, pred_constant))
mae_constant = mean_absolute_error(y_test, pred_constant)
print(f"   Mean training RUL: {mean_rul:.4f}")
print(f"   RMSE: {rmse_constant:.4f}, MAE: {mae_constant:.4f}")

# ------------------------------------------------------------
# 5. BASELINE B: Linear Regression on Current HI Only
# ------------------------------------------------------------
print("\n[5] Baseline B: Linear regression (current HI only)...")
lr = LinearRegression()
lr.fit(X_last_train.reshape(-1, 1), y_train)
pred_linear = lr.predict(X_last_test.reshape(-1, 1))
rmse_linear = np.sqrt(mean_squared_error(y_test, pred_linear))
mae_linear = mean_absolute_error(y_test, pred_linear)
print(f"   R² (training): {lr.score(X_last_train.reshape(-1, 1), y_train):.4f}")
print(f"   RMSE: {rmse_linear:.4f}, MAE: {mae_linear:.4f}")

# ------------------------------------------------------------
# 6. LSTM RESULTS (from your Section 5.3)
# ------------------------------------------------------------
lstm_rmse_mean = 0.246
lstm_rmse_std = 0.002
lstm_mae_mean = 0.215

# ------------------------------------------------------------
# 7. COMPARISON TABLE
# ------------------------------------------------------------
print("\n" + "="*70)
print("RUL BASELINE COMPARISON (held-out fault: drift)")
print("="*70)
print(f"{'Method':<40}{'RMSE':>10}{'MAE':>10}")
print("-"*60)
print(f"{'Constant (mean RUL)':<40}{rmse_constant:>10.4f}{mae_constant:>10.4f}")
print(f"{'Linear regression (current HI)':<40}{rmse_linear:>10.4f}{mae_linear:>10.4f}")
print(f"{'LSTM (reported)':<40}{lstm_rmse_mean:>10.4f}  (± {lstm_rmse_std:.3f})")
print("-"*60)

# ------------------------------------------------------------
# 8. INTERPRETATION
# ------------------------------------------------------------
print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)

# Find the best baseline
best_baseline_rmse = min(rmse_constant, rmse_linear)
best_baseline_name = "Constant" if rmse_constant < rmse_linear else "Linear Regression"

if lstm_rmse_mean < best_baseline_rmse:
    improvement = best_baseline_rmse - lstm_rmse_mean
    print(f"\n✅ LSTM outperforms the best naive baseline ({best_baseline_name})")
    print(f"   Improvement: {improvement:.4f} RMSE ({improvement/best_baseline_rmse*100:.1f}%)")
    print("\n   → The LSTM extracts genuine, if incomplete, degradation information.")
    print("   → Even where full generalisation to an unseen fault type fails.")
else:
    gap = lstm_rmse_mean - best_baseline_rmse
    print(f"\n⚠️ LSTM does NOT outperform the best naive baseline ({best_baseline_name})")
    print(f"   Gap: {gap:.4f} RMSE ({gap/best_baseline_rmse*100:.1f}%)")
    print("\n   → The LSTM's added complexity is not earning its keep on this task.")
    print("   → This reinforces that the RUL failure reflects a data-scarcity limitation,")
    print("     not an architectural weakness of an otherwise-strong model.")

# ------------------------------------------------------------
# 9. SAVE RESULTS
# ------------------------------------------------------------
print("\n[6] Saving results...")
import pandas as pd

results_df = pd.DataFrame([
    {'Method': 'Constant (mean RUL)', 'RMSE': rmse_constant, 'MAE': mae_constant},
    {'Method': 'Linear regression (current HI)', 'RMSE': rmse_linear, 'MAE': mae_linear},
    {'Method': 'LSTM (reported)', 'RMSE': lstm_rmse_mean, 'MAE': lstm_mae_mean},
])

output_path = os.path.join(PROJECT_ROOT, "05_results/rul_naive_baseline_comparison.csv")
results_df.to_csv(output_path, index=False)
print(f"   ✅ Results saved to {output_path}")

print("\n" + "="*70)
print("✅ BASELINE COMPARISON COMPLETE")
print("="*70)
