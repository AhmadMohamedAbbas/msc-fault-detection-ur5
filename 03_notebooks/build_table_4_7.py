#!/usr/bin/env python3
# build_table_4_7.py – Consolidate all baseline results into Table 4.7
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import numpy as np

# --- Load transfer results (filtered to 3 shared classes) ---
transfer = pd.read_csv('05_results/cross_domain_transfer_filtered_summary.csv')

# --- Build Table 4.7 ---
table_4_7 = pd.DataFrame([
    {
        'Model': 'Random Forest',
        'Notes': '200 trees, SMOTE',
        'Macro F1': 0.831,
        'Precision': 0.829,
        'Recall': 0.833
    },
    {
        'Model': 'SVM',
        'Notes': 'RBF, SMOTE, subsampled to 30k rows',
        'Macro F1': 0.746,
        'Precision': 0.728,
        'Recall': 0.778
    },
    {
        'Model': 'k-NN',
        'Notes': 'k=5, SMOTE',
        'Macro F1': 0.790,
        'Precision': 0.776,
        'Recall': 0.808
    },
    {
        'Model': 'Autoencoder',
        'Notes': 'binary anomaly, AUC-ROC=0.811 (Youden threshold)',
        'Macro F1': np.nan,  # binary, not macro
        'Precision': np.nan,
        'Recall': np.nan
    }
])

# Merge transfer F1
table_4_7 = table_4_7.merge(
    transfer[['model', 'transfer_macro_f1']].rename(
        columns={'model': 'Model', 'transfer_macro_f1': 'Transfer F1 (3-class, sim→real)'}),
    on='Model',
    how='left'
)

# Autoencoder has no transfer row – leave as NaN
print(table_4_7.to_string(index=False))

# Save
table_4_7.to_csv('05_results/table_4_7_baseline_comparison.csv', index=False)

print("\nFootnote for Table 4.7:")
print("Transfer F1 evaluated on the 3 classes present in real data")
print("(drift, none, payload) only. friction and contact were validated")
print("in simulation only; no real-robot data exists for either class.")
print("\nAutoencoder F1 (binary) is threshold-dependent; AUC-ROC is the primary metric.")
