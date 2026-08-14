#!/usr/bin/env python3
# build_table_4_8.py – CNN-LSTM vs Week 8 baselines
import pandas as pd

# Load Week 8 baseline table
table_4_7 = pd.read_csv('05_results/table_4_7_baseline_comparison.csv')

# CNN-LSTM row – fill in the numbers from evaluate_cnn_lstm.py
cnn_lstm_row = {
    'Model': 'CNN-LSTM (proposed)',
    'Notes': 'two-stream fusion, early stopping',
    'Macro F1': 0.779,        # ← replace with your actual Macro F1
    'Precision': None,        # add if computed, else leave None
    'Recall': None,           # add if computed, else leave None
    'Transfer F1 (3-class, sim→real)': None   # will be filled in Task 4
}

# Append to table
table_4_8 = pd.concat([table_4_7, pd.DataFrame([cnn_lstm_row])], ignore_index=True)

print(table_4_8.to_string(index=False))
table_4_8.to_csv('05_results/table_4_8_cnn_lstm_vs_baselines.csv', index=False)

print("\n⚠️ Transfer F1 for CNN-LSTM is NOT computed yet (Task 4 will fill it).")
