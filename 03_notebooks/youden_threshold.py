#!/usr/bin/env python3
# youden_threshold.py – Re-pick Autoencoder threshold using Youden's J
import numpy as np
import torch
from sklearn.metrics import roc_curve

# Load test data
data = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
X_test = data['X_test']
y_test = data['y_test']
y_binary = (y_test != 'none').astype(int)

# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Autoencoder(torch.nn.Module):
    def __init__(self, n_features=144, bottleneck=16):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(n_features, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, bottleneck), torch.nn.ReLU())
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(bottleneck, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, n_features))

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = Autoencoder().to(device)
model.load_state_dict(torch.load('04_models/autoencoder_baseline.pt', map_location=device))
model.eval()

# Reconstruction error
X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
with torch.no_grad():
    recon = model(X_test_t)
    recon_error = ((recon - X_test_t) ** 2).mean(dim=1).cpu().numpy()

# Youden's J = max(tpr - fpr)
fpr, tpr, thresholds = roc_curve(y_binary, recon_error)
youden_idx = np.argmax(tpr - fpr)
youden_threshold = thresholds[youden_idx]

# F1 at Youden threshold
from sklearn.metrics import f1_score
y_pred_youden = (recon_error > youden_threshold).astype(int)
f1_youden = f1_score(y_binary, y_pred_youden)

print(f"Youden's J threshold: {youden_threshold:.6f}")
print(f"F1 at Youden threshold: {f1_youden:.3f}")
print(f"Previous F1-max threshold F1: 0.649")
print(f"Improvement: {f1_youden - 0.649:+.3f}")
