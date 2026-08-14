#!/usr/bin/env python3
# coral_per_class_breakdown.py – per‑class F1 before/after CORAL
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from coral import coral_transform

# ─── Load data ──────────────────────────────────────────────────────────────
df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet')
feature_cols = [c for c in df.columns if c not in ['label','fault_type','severity','source','source_file']]

SHARED = ['drift', 'none', 'payload']
sim_mask  = (df['source']=='simulation_downsampled') & df['fault_type'].isin(SHARED)
real_mask = (df['source']=='real_ur5_rtde')          & df['fault_type'].isin(SHARED)

X_sim,  y_sim  = df.loc[sim_mask,  feature_cols].values, df.loc[sim_mask,  'fault_type'].values
X_real, y_real = df.loc[real_mask, feature_cols].values, df.loc[real_mask, 'fault_type'].values

# ─── Scale features ──────────────────────────────────────────────────────────
scaler = StandardScaler().fit(X_sim)
X_sim_s  = scaler.transform(X_sim)
X_real_s = scaler.transform(X_real)

# ─── CORAL alignment ─────────────────────────────────────────────────────────
X_sim_coral = coral_transform(X_sim_s, X_real_s)

# ─── Train Random Forest before CORAL ──────────────────────────────────────
X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_sim_s, y_sim)
rf_before = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
rf_before.fit(X_tr, y_tr)
y_pred_before = rf_before.predict(X_real_s)

# ─── Train Random Forest after CORAL ───────────────────────────────────────
X_tr_c, y_tr_c = SMOTE(random_state=42).fit_resample(X_sim_coral, y_sim)
rf_after = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
rf_after.fit(X_tr_c, y_tr_c)
y_pred_after = rf_after.predict(X_real_s)

# ─── Print classification reports ──────────────────────────────────────────
print("\n=== Per‑class F1 (Random Forest) ===")
print("\nBefore CORAL:")
report_before = classification_report(y_real, y_pred_before, digits=3, output_dict=True)
print(classification_report(y_real, y_pred_before, digits=3))

print("\nAfter CORAL:")
report_after = classification_report(y_real, y_pred_after, digits=3, output_dict=True)
print(classification_report(y_real, y_pred_after, digits=3))

# ─── Extract per‑class F1 from the reports ────────────────────────────────
print("\n=== Per‑class F1 improvement ===")
for cls in report_before.keys():
    if cls in ['accuracy', 'macro avg', 'weighted avg']:
        continue
    f1_before = report_before[cls]['f1-score']
    f1_after = report_after[cls]['f1-score']
    change = f1_after - f1_before
    print(f"{cls:10s}: before = {f1_before:.3f}, after = {f1_after:.3f}, change = {f1_after - f1_before:+.3f}")
