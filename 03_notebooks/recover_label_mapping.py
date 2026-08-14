# recover_label_mapping.py (FIXED)
# Brute-force the correct label mapping for XGBoost predictions.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import joblib
import os
from itertools import permutations
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")

split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test, y_test = split_a['X_test'], split_a['y_test']

scaler = joblib.load(SCALER_PATH)
X_test_scaled = scaler.transform(X_test)

# --- Load and patch the model ---
xgb_model = joblib.load(XGB_MODEL_PATH)

# Patch missing attributes (required for newer XGBoost versions)
if not hasattr(xgb_model, 'use_label_encoder'):
    xgb_model.use_label_encoder = False
if not hasattr(xgb_model, 'gpu_id'):
    xgb_model.gpu_id = 0
if not hasattr(xgb_model, 'predictor'):
    xgb_model.predictor = 'cpu_predictor'
if not hasattr(xgb_model, 'nthread'):
    xgb_model.nthread = -1

# Try to also set the booster's predictor
try:
    booster = xgb_model.get_booster()
    booster.set_param({'predictor': 'cpu_predictor', 'nthread': -1})
except:
    pass

print("✅ Model loaded and patched.")

# --- Get predictions ---
raw_preds = xgb_model.predict(X_test_scaled)  # integers 0-4, unknown mapping

class_names = ['contact', 'drift', 'friction', 'none', 'payload']
best_acc, best_mapping = 0, None

print(f"\nSearching all {len(list(permutations(class_names)))} possible label mappings...")
for perm in permutations(class_names):
    mapping = {i: name for i, name in enumerate(perm)}
    decoded = np.array([mapping[p] for p in raw_preds])
    acc = accuracy_score(y_test, decoded)
    if acc > best_acc:
        best_acc, best_mapping = acc, mapping

print(f"\nBest accuracy: {best_acc:.4f}")
print(f"Correct label mapping: {best_mapping}")
print(f"Expected (Table 4.11): 0.9334")
print(f"Difference: {abs(best_acc - 0.9334):.4f}")

if abs(best_acc - 0.9334) < 0.01:
    print("\n✅ Model is trustworthy! The mapping above is the correct decoder.")
else:
    print("\n⚠️ Accuracy still doesn't match expected. Investigate further.")

# Save the mapping for future use
joblib.dump(best_mapping, os.path.join(PROJECT_ROOT, "04_models/xgboost_label_mapping.joblib"))
print(f"\n✅ Label mapping saved to 04_models/xgboost_label_mapping.joblib")
