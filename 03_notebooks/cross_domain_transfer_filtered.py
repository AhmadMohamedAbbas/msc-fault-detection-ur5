#!/usr/bin/env python3
# cross_domain_transfer_filtered.py – Sim‑to‑real transfer test
# FILTERED to only include classes present in the real test set.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# --- 1. Load Split B ---
data = np.load('02_data/combined/ml_ready/split_B_crossdomain.npz', allow_pickle=True)
X_sim, y_sim   = data['X_train'], data['y_train']   # simulation = training set
X_real, y_real = data['X_test'],  data['y_test']    # real robot  = test set

# --- 2. Find which classes actually exist in the real test set ---
real_classes = np.unique(y_real)
print("Classes present in real test set:", real_classes)

# --- 3. Filter both sets to only those classes ---
# Create a boolean mask for each set
sim_mask = np.isin(y_sim, real_classes)
real_mask = np.isin(y_real, real_classes)

X_sim_f = X_sim[sim_mask]
y_sim_f = y_sim[sim_mask]
X_real_f = X_real[real_mask]
y_real_f = y_real[real_mask]

print(f"Simulation training set after filtering: {len(X_sim_f)} rows")
print(f"Real test set after filtering: {len(X_real_f)} rows")
print("Class distribution in filtered real test set:")
unique, counts = np.unique(y_real_f, return_counts=True)
for cls, cnt in zip(unique, counts):
    print(f"  {cls}: {cnt}")

# --- 4. Apply SMOTE to the filtered simulation training set ---
labels, counts = np.unique(y_sim_f, return_counts=True)
print("\nSimulation (train) class distribution (filtered):")
for l, c in zip(labels, counts):
    print(f"  {l:10s}: {c}")
ratio = counts.max() / counts.min()
print(f"Sim-only imbalance ratio = {ratio:.2f} : 1")
X_sim_f, y_sim_f = SMOTE(random_state=42).fit_resample(X_sim_f, y_sim_f)
print(f"After SMOTE: {len(X_sim_f)} simulation training rows")

# --- 5. Define models (same hyperparameters as before) ---
models = {
    'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                              n_jobs=-1, random_state=42),
    'k-NN':          KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1),
    'SVM':           SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42),
}

# In‑domain F1 values from Table 4.7 (from Split A) – we keep these for the gap calculation
in_domain_f1 = {'Random Forest': 0.831, 'k-NN': 0.790, 'SVM': 0.746}
SVM_SUBSAMPLE_THRESHOLD = 30000

rows = []
for name, model in models.items():
    X_fit, y_fit = X_sim_f, y_sim_f
    if name == 'SVM' and len(X_fit) > SVM_SUBSAMPLE_THRESHOLD:
        print(f"SVM: subsampling {len(X_fit)} rows to {SVM_SUBSAMPLE_THRESHOLD} (same rule as Task 4)")
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_fit), SVM_SUBSAMPLE_THRESHOLD, replace=False)
        X_fit, y_fit = X_fit[idx], y_fit[idx]

    print(f"\nTraining {name} on simulation-only data ({len(X_fit)} rows)...")
    model.fit(X_fit, y_fit)
    y_pred = model.predict(X_real_f)

    # Compute transfer metrics
    transfer_f1  = f1_score(y_real_f, y_pred, average='macro')
    transfer_acc = accuracy_score(y_real_f, y_pred)
    gap = in_domain_f1[name] - transfer_f1

    print(f"{name}: transfer macro F1 = {transfer_f1:.3f}, accuracy = {transfer_acc:.3f}, gap = {gap:+.3f}")

    # Save model and confusion matrix
    joblib.dump(model, f"04_models/{name.lower().replace(' ', '_')}_simonly_filtered.joblib")
    np.save(f"05_results/{name.lower().replace(' ', '_')}_transfer_confusion_filtered.npy",
            confusion_matrix(y_real_f, y_pred))

    rows.append({
        'model': name,
        'transfer_macro_f1': transfer_f1,
        'transfer_accuracy': transfer_acc,
        'in_domain_f1': in_domain_f1[name],
        'gap': gap
    })

# --- 6. Save summary CSV ---
df = pd.DataFrame(rows)
df.to_csv('05_results/cross_domain_transfer_filtered_summary.csv', index=False)
print("\nSaved: 05_results/cross_domain_transfer_filtered_summary.csv")

# --- 7. Print per‑class report for the Random Forest model (to see which classes struggle) ---
print("\n--- Per‑class breakdown for Random Forest (filtered) ---")
rf_model = models['Random Forest']  # re‑use the trained model
y_pred_rf = rf_model.predict(X_real_f)
print(classification_report(y_real_f, y_pred_rf, digits=3))
