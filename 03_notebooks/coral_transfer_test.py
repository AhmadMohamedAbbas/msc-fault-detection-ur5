#!/usr/bin/env python3
# coral_transfer_test.py -- CORRECTED: adds StandardScaler (missing in the original
# version) and the SVM subsampling safeguard (missing, caused the hang)
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
from coral import coral_transform

df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet')
feature_cols = [c for c in df.columns if c not in
                ['label','fault_type','severity','source','source_file']]

SHARED = ['drift', 'none', 'payload']
sim_mask  = (df['source']=='simulation_downsampled') & df['fault_type'].isin(SHARED)
real_mask = (df['source']=='real_ur5_rtde')          & df['fault_type'].isin(SHARED)

X_sim,  y_sim  = df.loc[sim_mask,  feature_cols].values, df.loc[sim_mask,  'fault_type'].values
X_real, y_real = df.loc[real_mask, feature_cols].values, df.loc[real_mask, 'fault_type'].values
print(f"Simulation samples: {len(X_sim)}, Real samples: {len(X_real)}")

# --- FIX 1: scale BEFORE anything else, fit on sim (training) data only ---
scaler = StandardScaler().fit(X_sim)
X_sim_s  = scaler.transform(X_sim)
X_real_s = scaler.transform(X_real)

# CORAL now operates on SCALED features -- the standard way it's used in the
# literature, and what makes the covariance alignment numerically well-behaved:
X_sim_coral = coral_transform(X_sim_s, X_real_s)

SVM_SUBSAMPLE_THRESHOLD = 30000   # same safeguard as Week 8 Task 4/Task 7

def maybe_subsample(X, y, name):
    if name == 'SVM' and len(X) > SVM_SUBSAMPLE_THRESHOLD:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X), SVM_SUBSAMPLE_THRESHOLD, replace=False)
        print(f"  SVM: subsampling {len(X)} -> {SVM_SUBSAMPLE_THRESHOLD} rows")
        return X[idx], y[idx]
    return X, y

models = {
    'Random Forest': lambda: RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42),
    'k-NN':          lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    'SVM':           lambda: SVC(kernel='rbf', C=1.0, class_weight='balanced', random_state=42),
}

results = []
for name, make_model in models.items():
    print(f"\n--- {name} ---")
    # Before CORAL (scaled, not aligned):
    X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_sim_s, y_sim)
    X_tr, y_tr = maybe_subsample(X_tr, y_tr, name)
    model = make_model().fit(X_tr, y_tr)
    f1_before = f1_score(y_real, model.predict(X_real_s), average='macro')

    # After CORAL (scaled AND aligned):
    X_tr_c, y_tr_c = SMOTE(random_state=42).fit_resample(X_sim_coral, y_sim)
    X_tr_c, y_tr_c = maybe_subsample(X_tr_c, y_tr_c, name)
    model_c = make_model().fit(X_tr_c, y_tr_c)
    f1_after = f1_score(y_real, model_c.predict(X_real_s), average='macro')

    print(f"{name}: before CORAL = {f1_before:.3f}, after CORAL = {f1_after:.3f}, change = {f1_after-f1_before:+.3f}")
    results.append({'model': name, 'f1_before_coral': f1_before, 'f1_after_coral': f1_after, 'change': f1_after - f1_before})

pd.DataFrame(results).to_csv('05_results/coral_transfer_comparison.csv', index=False)
