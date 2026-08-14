#!/usr/bin/env python3
# rul_regression_synthetic.py (TRAJECTORY SPLIT FIX + CSV SAVE)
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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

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
    hi_data[(fault, severity)] = np.load(os.path.join(HI_DIR, f))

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

# ------------------------------------------------------------
# 3. SPLIT BY TRAJECTORY (Leakage-safe)
# ------------------------------------------------------------
train_faults = ['payload', 'friction', 'contact']
test_faults = ['drift']

print(f"\n[3] Splitting by trajectory (Leakage-safe)...")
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
# 4. LSTM MODEL & TRAINING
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
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32).unsqueeze(-1), torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader = make_loader(X_val, y_val, shuffle=False)
test_loader = make_loader(X_test, y_test, shuffle=False)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

best_loss = float('inf')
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
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'rul_lstm_best.pt'))
    if epoch % 10 == 0:
        print(f"   Epoch {epoch}: val_loss={val_loss:.6f}")

# ------------------------------------------------------------
# 5. EVALUATE & PLOT
# ------------------------------------------------------------
print("\n[4] Evaluating on unseen test trajectory...")
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'rul_lstm_best.pt')))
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

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(all_targets, all_preds, alpha=0.5, s=10)
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
axes[0].set_xlabel('True RUL (normalized)')
axes[0].set_ylabel('Predicted RUL (normalized)')
axes[0].set_title(f'RUL Predictions (Test: {test_faults[0]})\nRMSE={rmse:.4f}, MAE={mae:.4f}')

residuals = all_targets - all_preds
axes[1].scatter(all_preds, residuals, alpha=0.5, s=10)
axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Predicted RUL')
axes[1].set_ylabel('Residual')
axes[1].set_title('Residual Plot')

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, 'fig_rul_synthetic_results.png')
plt.savefig(plot_path, dpi=200)
print(f"\n✅ Plot saved to {plot_path}")

# ------------------------------------------------------------
# 6. SAVE RESULTS TO CSV (THE FIX)
# ------------------------------------------------------------
results_df = pd.DataFrame([{
    'rmse': rmse,
    'mae': mae,
    'test_samples': len(all_targets)
}])
csv_path = os.path.join(OUTPUT_DIR, 'rul_synthetic_results.csv')
results_df.to_csv(csv_path, index=False)
print(f"✅ Results CSV saved to {csv_path}")
print("✅ SYNTHETIC RUL REGRESSION COMPLETE")
