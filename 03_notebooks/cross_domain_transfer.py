#!/usr/bin/env python3
# cross_domain_transfer.py -- Train on simulation ONLY, test on real UR5 ONLY
# Runs all 3 supervised baselines (RF, k-NN, SVM) on Split B and records the transfer gap
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import numpy as np, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE

data = np.load('02_data/combined/ml_ready/split_B_crossdomain.npz', allow_pickle=True)
X_sim, y_sim   = data['X_train'], data['y_train']   # simulation = training set
X_real, y_real = data['X_test'],  data['y_test']    # real robot  = test set (never trained on)

# The whole combined dataset had a 6.78:1 imbalance -- the simulation-only partition is
# expected to be similarly skewed, so apply the SAME SMOTE treatment used in Tasks 2-4,
# keeping the comparison against Table 4.7 fair. The real-only test set is never touched.
labels, counts = np.unique(y_sim, return_counts=True)
print("Simulation (train) class distribution:")
for l, c in zip(labels, counts):
    print(f"  {l:10s}: {c}")
print(f"Sim-only imbalance ratio = {counts.max()/counts.min():.2f} : 1")

X_sim, y_sim = SMOTE(random_state=42).fit_resample(X_sim, y_sim)
print(f"After SMOTE: {len(X_sim)} simulation training rows")

models = {
    'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                              n_jobs=-1, random_state=42),
    'k-NN':          KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1),
    'SVM':           SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42),
}

# Confirmed in-domain (Split A) test macro F1 from Tasks 2-4 this week (Table 4.7 so far):
in_domain_f1 = {'Random Forest': 0.831, 'k-NN': 0.790, 'SVM': 0.746}
SVM_SUBSAMPLE_THRESHOLD = 30000   # same threshold applied in Task 4 for the in-domain SVM

rows = []
for name, model in models.items():
    X_fit, y_fit = X_sim, y_sim
    if name == 'SVM' and len(X_fit) > SVM_SUBSAMPLE_THRESHOLD:
        print(f"SVM: subsampling {len(X_fit)} rows to {SVM_SUBSAMPLE_THRESHOLD} (same rule as Task 4)")
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_fit), SVM_SUBSAMPLE_THRESHOLD, replace=False)
        X_fit, y_fit = X_fit[idx], y_fit[idx]

    print(f"\nTraining {name} on simulation-only data ({len(X_fit)} rows)...")
    model.fit(X_fit, y_fit)
    y_pred = model.predict(X_real)

    transfer_f1  = f1_score(y_real, y_pred, average='macro')
    transfer_acc = accuracy_score(y_real, y_pred)
    gap = in_domain_f1[name] - transfer_f1

    print(f"{name}: transfer macro F1 = {transfer_f1:.3f}, accuracy = {transfer_acc:.3f}, gap = {gap:+.3f}")
    joblib.dump(model, f"04_models/{name.lower().replace(' ', '_')}_simonly.joblib")
    np.save(f"05_results/{name.lower().replace(' ', '_')}_transfer_confusion.npy",
            confusion_matrix(y_real, y_pred))

    rows.append({'model': name, 'transfer_macro_f1': transfer_f1,
                 'transfer_accuracy': transfer_acc, 'in_domain_f1': in_domain_f1[name],
                 'gap': gap})

pd.DataFrame(rows).to_csv('05_results/cross_domain_transfer_summary.csv', index=False)
print("\nSaved: 05_results/cross_domain_transfer_summary.csv")
