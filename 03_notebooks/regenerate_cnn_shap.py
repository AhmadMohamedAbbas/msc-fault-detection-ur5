# regenerate_cnn_shap.py
# Compute CNN-LSTM SHAP values on the fusion branch using current parquet.

import numpy as np
import pandas as pd
import torch
import joblib
import os
import shap
from torch.utils.data import TensorDataset, DataLoader

from cnn_lstm_fusion import CNNLSTMFusion

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
CNN_MODEL_DIR = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds")
SHAP_DIR = os.path.join(PROJECT_ROOT, "05_results/shap_analysis")
os.makedirs(SHAP_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

print("="*70)
print("REGENERATING CNN-LSTM SHAP (from current parquet)")
print("="*70)

# Load data
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']
y_test = split_a['y_test']

df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
te_start, te_end = 96, 126
fusion_feature_names = feature_cols[te_start:te_end]

seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
X_seq_test = X_seq_all[split_a['idx_test']]

X_fus_test = X_test[:, te_start:te_end]

# Load CNN-LSTM model (use first seed)
cnn_model = None
for seed in range(10):
    model_path = os.path.join(CNN_MODEL_DIR, f"cnn_lstm_seed_{seed}.pt")
    if os.path.exists(model_path):
        cnn_model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
        cnn_model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        cnn_model.eval()
        print(f"   Loaded CNN-LSTM seed {seed}")
        break

if cnn_model is None:
    print("❌ No CNN-LSTM model found!")
    exit(1)

# Define predictor
def fusion_predict(fusion_inputs):
    dummy_seq = torch.zeros((len(fusion_inputs), 125, 30)).to(DEVICE)
    fusion_tensor = torch.tensor(fusion_inputs, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        out = cnn_model(dummy_seq, fusion_tensor)
    return torch.softmax(out, dim=1).cpu().numpy()

# SHAP DeepExplainer
background_fusion = X_fus_test[:100]
deep_explainer = shap.DeepExplainer(lambda x: fusion_predict(x), background_fusion)

n_samples = min(500, len(X_fus_test))
test_fusion = X_fus_test[:n_samples]
shap_values = deep_explainer.shap_values(test_fusion)

# Aggregate: mean(|SHAP|) across samples and classes
if isinstance(shap_values, list):
    shap_array = np.stack(shap_values, axis=2)
else:
    shap_array = shap_values

mean_abs_shap = np.abs(shap_array).mean(axis=(0, 1))

# Save top-20
imp_df = pd.DataFrame({
    'feature': fusion_feature_names,
    'mean_abs_shap': mean_abs_shap
}).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
imp_df['rank'] = imp_df.index + 1

out_path = os.path.join(SHAP_DIR, "cnn_shap_current_parquet.csv")
imp_df.to_csv(out_path, index=False)
print(f"\n✅ Saved to {out_path}")
print(f"Top 5 CNN-LSTM SHAP features:\n{imp_df.head(5)[['rank', 'feature', 'mean_abs_shap']].to_string(index=False)}")
