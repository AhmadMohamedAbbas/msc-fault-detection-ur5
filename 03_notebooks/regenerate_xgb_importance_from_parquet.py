# regenerate_xgb_importance_from_parquet.py
# Recompute XGBoost feature importance on the current parquet.

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")

print("="*70)
print("REGENERATING XGBoost IMPORTANCE (from current parquet)")
print("="*70)

# Load data
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_train = split_a['X_train']
y_train = split_a['y_train']
X_test = split_a['X_test']
y_test = split_a['y_test']

# Load feature names from parquet
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
print(f"Features: {len(feature_cols)}")

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train_scaled, y_train)

# Train
import xgboost as xgb
model = xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6,
                          objective='multi:softmax', num_class=5,
                          subsample=0.8, colsample_bytree=0.8, random_state=42)
model.fit(X_res, y_res)

# Importance
importance = model.feature_importances_
imp_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': importance
}).sort_values('importance', ascending=False).reset_index(drop=True)
imp_df['rank'] = imp_df.index + 1

# Save
out_path = os.path.join(PROJECT_ROOT, "05_results/xgb_importance_current_parquet.csv")
imp_df.to_csv(out_path, index=False)
print(f"\n✅ Saved to {out_path}")
print(f"Top 5 features:\n{imp_df.head(5)[['rank', 'feature', 'importance']].to_string(index=False)}")
