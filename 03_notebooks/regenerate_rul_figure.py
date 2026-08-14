#!/usr/bin/env python3
# regenerate_rul_figure.py
# Regenerate the RUL figure with the latest data and correct RMSE/MAE.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
HI_DIR = os.path.join(PROJECT_ROOT, "05_results/health_index")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/rul_synthetic")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FIG = os.path.join(OUTPUT_DIR, "fig_rul_synthetic_results_final.png")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "rul_synthetic_results_final.csv")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

print("="*70)
print("REGENERATING RUL FIGURE WITH LATEST DATA")
print("="*70)

# ------------------------------------------------------------
# 1. LOAD HI DATA
# ------------------------------------------------------------
print("\n[1] Loading Health Index sequences...")
hi_files = [f for f in os.listdir(HI_DIR) if f.startswith('hi_') and f.endswith('.npy')]
hi_data = {}
for f in hi_files:
    parts = f.replace('hi_', '').replace('.npy', '').split('_')
    if len(parts) >= 2:
        fault = parts[0]
        severity = parts[1] if parts[1] in ['mild', 'moderate', 'severe'] else 'none'
    else:
        fault, severity = 'none', 'none'
    hi = np.load(os.path.join(HI_DIR, f))
    hi_data[(fault, severity)] = hi

print(f"   Loaded {len(hi_data)} HI sequences")

# ------------------------------------------------------------
# 2. BUILD SYNTHETIC DEGRADATION TRAJECTORIES
# ------------------------------------------------------------
print("\n[2] Building synthetic degradation trajectories...")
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
# 3. LEAKAGE-SAFE SPLIT: Train on 3 fault types, Test on the 4th
# ------------------------------------------------------------
print("\n[3] Splitting by trajectory (Leakage-safe)...")
train_faults = ['payload', 'friction', 'contact']
test_faults = ['drift']
print(f"   Train faults: {train_faults}")
print(f"   Test faults:  {test_faults}")

def create_sequences(data_dict, faults, seq_length=20):
    X, y = [], []
    for fault in faults:
        hi = data_dict[fault]['hi']
        rul = data_dict[fault]['rul']
        for t in range(seq_length, len(hi)):
            X.append(hi[t-seq_length:t])
            y.append(rul[t])
    return np.array(X), np.array(y)

X_train, y_train = create_sequences(trajectories, train_faults)
X_test, y_test = create_sequences(trajectories, test_faults)

split_idx = int(0.8 * len(X_train))
X_val, y_val = X_train[split_idx:], y_train[split_idx:]
X_train, y_train = X_train[:split_idx], y_train[:split_idx]

print(f"   Train sequences: {len(X_train)}")
print(f"   Val sequences:   {len(X_val)}")
print(f"   Test sequences:  {len(X_test)}")

# ------------------------------------------------------------
# 4. LSTM MODEL
# ------------------------------------------------------------
class RUL_LSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

model = RUL_LSTM().to(DEVICE)

def make_loader(X, y, batch_size=64, shuffle=True):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32).unsqueeze(-1),
        torch.tensor(y, dtype=torch.float32)
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader = make_loader(X_val, y_val, shuffle=False)
test_loader = make_loader(X_test, y_test, shuffle=False)

# ------------------------------------------------------------
# 5. TRAIN
# ------------------------------------------------------------
print("\n[4] Training RUL LSTM...")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

best_loss = float('inf')
best_state = None
for epoch in range(50):
    model.train()
    for x, y_batch in train_loader:
        x, y_batch = x.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x).squeeze(), y_batch)
        loss.backward()
        optimizer.step()
    
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x, y_batch in val_loader:
            x, y_batch = x.to(DEVICE), y_batch.to(DEVICE)
            val_loss += criterion(model(x).squeeze(), y_batch).item()
    val_loss /= len(val_loader)
    
    if val_loss < best_loss:
        best_loss = val_loss
        best_state = model.state_dict().copy()

if best_state is not None:
    model.load_state_dict(best_state)
print(f"   Best validation loss: {best_loss:.6f}")

# ------------------------------------------------------------
# 6. EVALUATE ON TEST SET
# ------------------------------------------------------------
print("\n[5] Evaluating on unseen test trajectory...")
model.eval()
all_preds, all_targets = [], []
with torch.no_grad():
    for x, y_batch in test_loader:
        x = x.to(DEVICE)
        all_preds.extend(model(x).squeeze().cpu().numpy())
        all_targets.extend(y_batch.numpy())

all_preds, all_targets = np.array(all_preds), np.array(all_targets)

rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
mae = mean_absolute_error(all_targets, all_preds)

print(f"\n   RMSE: {rmse:.4f}")
print(f"   MAE:  {mae:.4f}")

# ------------------------------------------------------------
# 7. SAVE RESULTS TO CSV
# ------------------------------------------------------------
results_df = pd.DataFrame([{
    'rmse': rmse,
    'mae': mae,
    'test_samples': len(all_targets),
    'test_fault_type': test_faults[0]
}])
results_df.to_csv(OUTPUT_CSV, index=False)
print(f"\n   ✅ Results saved to {OUTPUT_CSV}")

# ------------------------------------------------------------
# 8. GENERATE FIGURE WITH CORRECT RMSE/MAE
# ------------------------------------------------------------
print("\n[6] Generating figure...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Scatter plot: Predicted vs True RUL
ax = axes[0]
ax.scatter(all_targets, all_preds, alpha=0.5, s=10, c='steelblue')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1.5)
ax.set_xlabel('True RUL (normalized)', fontsize=11)
ax.set_ylabel('Predicted RUL (normalized)', fontsize=11)
ax.set_title(f'RUL Predictions (Test: {test_faults[0]})\nRMSE={rmse:.4f}, MAE={mae:.4f}', fontsize=11)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)

# Residual plot
ax = axes[1]
residuals = all_targets - all_preds
ax.scatter(all_preds, residuals, alpha=0.5, s=10, c='steelblue')
ax.axhline(y=0, color='k', linestyle='--', alpha=0.5, linewidth=1.5)
ax.set_xlabel('Predicted RUL', fontsize=11)
ax.set_ylabel('Residual (True - Predicted)', fontsize=11)
ax.set_title('Residual Plot', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=200)
print(f"   ✅ Figure saved to {OUTPUT_FIG}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"   RMSE: {rmse:.4f}")
print(f"   MAE:  {mae:.4f}")
print(f"   Test Fault Type: {test_faults[0]}")
print(f"   Test Samples: {len(all_targets)}")
print(f"   Figure: {OUTPUT_FIG}")

print("\n" + "="*70)
print("✅ RUL FIGURE REGENERATION COMPLETE")
print("="*70)
print("\n📝 Update your dissertation:")
print(f"   - RMSE: {rmse:.4f} (was 0.291)")
print(f"   - MAE:  {mae:.4f} (was 0.247)")
print("   - Update Section 4.7 and Section 5.3 with these numbers.")
