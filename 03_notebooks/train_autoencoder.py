#!/usr/bin/env python3
# train_autoencoder.py -- PyTorch Autoencoder anomaly detector, trained on normal-only data
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

data = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
X_train, y_train = data['X_train'], data['y_train']
X_test,  y_test  = data['X_test'],  data['y_test']

# Autoencoder only trains on the healthy/no-fault windows.
# NOTE: this dataset's fault_type values are short-form: 'none','drift','payload',
# 'contact','friction' -- the healthy class is labelled 'none', NOT 'normal'.
X_train_normal = X_train[y_train == 'none']
print(f"Training Autoencoder on {len(X_train_normal)} normal-only ('none') windows")

class Autoencoder(nn.Module):
    def __init__(self, n_features=144, bottleneck=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(),
            nn.Linear(64, bottleneck), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 64), nn.ReLU(),
            nn.Linear(64, n_features))

    def forward(self, x):
        return self.decoder(self.encoder(x))

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Autoencoder().to(device)
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

X_tensor = torch.tensor(X_train_normal, dtype=torch.float32).to(device)
n_epochs, batch_size = 100, 256

for epoch in range(n_epochs):
    perm = torch.randperm(len(X_tensor))
    epoch_loss = 0.0
    for i in range(0, len(X_tensor), batch_size):
        idx = perm[i:i+batch_size]
        batch = X_tensor[idx]
        optimiser.zero_grad()
        recon = model(batch)
        loss = loss_fn(recon, batch)
        loss.backward()
        optimiser.step()
        epoch_loss += loss.item()
    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d}  loss={epoch_loss/len(X_tensor):.5f}")

torch.save(model.state_dict(), '04_models/autoencoder_baseline.pt')

# --- Reconstruction error as anomaly score on the FULL test set (normal + all faults) ---
model.eval()
with torch.no_grad():
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    recon = model(X_test_t)
    recon_error = ((recon - X_test_t) ** 2).mean(dim=1).cpu().numpy()

y_binary = (y_test != 'none').astype(int)   # 1 = any fault, 0 = none (healthy)
auc = roc_auc_score(y_binary, recon_error)
fpr, tpr, thresholds = roc_curve(y_binary, recon_error)

print(f"\nAnomaly detection AUC-ROC: {auc:.3f}")

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='#1A6EBF', label=f'AUC = {auc:.3f}')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('Autoencoder Anomaly Detection -- ROC Curve'); plt.legend()
plt.tight_layout()
plt.savefig('05_results/autoencoder_roc_curve.png', dpi=200)
