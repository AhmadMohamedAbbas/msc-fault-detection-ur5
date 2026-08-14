#!/usr/bin/env python3
"""
check_friction_contact_corrected.py
Check if effort features are still important for friction/contact after correction.
Reuses the same logic from Week 9, pointed at corrected data.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Load corrected data
features_path = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
df = pd.read_parquet(features_path)

# Focus on simulation data only (friction and contact only exist in sim)
df_sim = df[df['source'] == 'simulation_downsampled']

# Keep only relevant classes
relevant_classes = ['none', 'friction', 'contact']
df_sim = df_sim[df_sim['fault_type'].isin(relevant_classes)]

print(f"✅ Loaded {len(df_sim)} simulation windows")
print(f"   Classes: {df_sim['fault_type'].unique()}")

# Features
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
effort_cols = [c for c in feature_cols if 'eff' in c]
non_effort_cols = [c for c in feature_cols if 'eff' not in c]

X_all = df_sim[feature_cols].values
y = df_sim['fault_type'].values

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

# 1. All features
rf.fit(X_train_scaled, y_train)
y_pred = rf.predict(X_test_scaled)
f1_all = f1_score(y_test, y_pred, average='macro')
print(f"\nAll features:       {f1_all:.4f}")

# 2. Without effort features
# Get indices of non-effort features
non_effort_indices = [feature_cols.index(c) for c in non_effort_cols]
X_train_no_effort = X_train_scaled[:, non_effort_indices]
X_test_no_effort = X_test_scaled[:, non_effort_indices]

rf.fit(X_train_no_effort, y_train)
y_pred_no_effort = rf.predict(X_test_no_effort)
f1_no_effort = f1_score(y_test, y_pred_no_effort, average='macro')
print(f"Without effort features: {f1_no_effort:.4f}")

# 3. Effort-only features
effort_indices = [feature_cols.index(c) for c in effort_cols]
X_train_effort_only = X_train_scaled[:, effort_indices]
X_test_effort_only = X_test_scaled[:, effort_indices]

rf.fit(X_train_effort_only, y_train)
y_pred_effort_only = rf.predict(X_test_effort_only)
f1_effort_only = f1_score(y_test, y_pred_effort_only, average='macro')
print(f"Effort-only features:   {f1_effort_only:.4f}")

print(f"\nDrop in performance: {f1_all - f1_no_effort:.4f}")

# Compare with original (from earlier runs)
print("\nComparison with original (from Week 9):")
print("   Original all features:   ~0.87")
print("   Original without effort: ~0.78")
print("   Drop: ~0.09")
print(f"\n   Corrected all features:   {f1_all:.4f}")
print(f"   Corrected without effort: {f1_no_effort:.4f}")
print(f"   Drop: {f1_all - f1_no_effort:.4f}")
