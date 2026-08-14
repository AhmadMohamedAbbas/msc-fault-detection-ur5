#!/usr/bin/env python3
# pick_ae_threshold.py – Find best threshold for Autoencoder anomaly detection
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import torch
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix
import joblib
import matplotlib.pyplot as plt

# --- 1. Load test data ---
data = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
X_test = data['X_test']
y_test = data['y_test']

# Binary labels: 1 = any fault, 0 = normal ('none')
y_binary = (y_test != 'none').astype(int)

# --- 2. Load the trained Autoencoder model ---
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

# --- 3. Compute reconstruction error on test set ---
X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
with torch.no_grad():
    recon = model(X_test_t)
    recon_error = ((recon - X_test_t) ** 2).mean(dim=1).cpu().numpy()

# --- 4. Find threshold that maximises F1 score ---
# Generate a range of thresholds from min to max reconstruction error
thresholds = np.linspace(recon_error.min(), recon_error.max(), 1000)
f1_scores = [f1_score(y_binary, recon_error > t) for t in thresholds]
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

print(f"Best threshold: {best_threshold:.6f}")
print(f"F1 score at best threshold: {best_f1:.3f}")

# --- 5. Confusion matrix at best threshold ---
y_pred = (recon_error > best_threshold).astype(int)
cm = confusion_matrix(y_binary, y_pred)
print("\nConfusion matrix (rows: true, cols: predicted):")
print("         Predicted Normal   Predicted Fault")
print(f"True Normal     {cm[0,0]:5d}          {cm[0,1]:5d}")
print(f"True Fault      {cm[1,0]:5d}          {cm[1,1]:5d}")

# --- 6. (Optional) Plot reconstruction error distribution ---
plt.figure(figsize=(8, 4))
plt.hist(recon_error[y_binary == 0], bins=50, alpha=0.6, label='Normal', color='#1A6EBF')
plt.hist(recon_error[y_binary == 1], bins=50, alpha=0.6, label='Fault', color='#991B1B')
plt.axvline(best_threshold, color='black', linestyle='--', label=f'Threshold = {best_threshold:.4f}')
plt.xlabel('Reconstruction Error (MSE)')
plt.ylabel('Count')
plt.title('Autoencoder Reconstruction Error Distribution – Normal vs Fault')
plt.legend()
plt.tight_layout()
plt.savefig('05_results/autoencoder_error_distribution.png', dpi=150)
print("\nSaved error distribution plot to 05_results/autoencoder_error_distribution.png")
