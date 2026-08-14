#!/usr/bin/env python3
# verify_pairwise_table.py
# Check that the pairwise Bonferroni table matches the saved CSV.

import pandas as pd
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
CSV_PATH = os.path.join(PROJECT_ROOT, "05_results/pairwise_bonferroni_7models.csv")

# Expected table from your supervisor's message
expected = {
    ("Ensemble", "Random Forest"): {"diff": 0.0129, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Ensemble", "XGBoost"): {"diff": 0.0036, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Ensemble", "k-NN"): {"diff": 0.0501, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Ensemble", "CNN-LSTM"): {"diff": 0.0502, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Ensemble", "SVM"): {"diff": 0.0627, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Ensemble", "LSTM-Only"): {"diff": 0.0662, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("XGBoost", "Random Forest"): {"diff": 0.0092, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("XGBoost", "CNN-LSTM"): {"diff": 0.0466, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("XGBoost", "k-NN"): {"diff": 0.0465, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("XGBoost", "SVM"): {"diff": 0.0591, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("XGBoost", "LSTM-Only"): {"diff": 0.0625, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Random Forest", "k-NN"): {"diff": 0.0373, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Random Forest", "CNN-LSTM"): {"diff": 0.0374, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Random Forest", "SVM"): {"diff": 0.0498, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("Random Forest", "LSTM-Only"): {"diff": 0.0533, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("CNN-LSTM", "LSTM-Only"): {"diff": 0.0159, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("k-NN", "SVM"): {"diff": 0.0126, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("k-NN", "LSTM-Only"): {"diff": 0.0160, "p_raw": 0.001953, "p_corr": 0.041016, "sig": True},
    ("CNN-LSTM", "SVM"): {"diff": 0.0125, "p_raw": 0.003906, "p_corr": 0.082031, "sig": False},
    ("k-NN", "CNN-LSTM"): {"diff": 0.0001, "p_raw": 0.322266, "p_corr": 1.000000, "sig": False},
    ("SVM", "LSTM-Only"): {"diff": 0.0035, "p_raw": 0.275391, "p_corr": 1.000000, "sig": False},
}

print("="*70)
print("PAIRWISE BONFERRONI TABLE VERIFICATION")
print("="*70)

if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
    print(f"\n✅ CSV loaded from: {CSV_PATH}")
    print(f"   Rows: {len(df)}")
    print(f"   Columns: {list(df.columns)}")
    
    # Show first few rows
    print("\nFirst 5 rows from CSV:")
    print(df.head(5).to_string(index=False))
    
    # Check each expected pair against the CSV
    print("\n" + "="*70)
    print("VERIFICATION RESULTS")
    print("="*70)
    
    all_match = True
    for (m1, m2), values in expected.items():
        # Find the row in CSV
        row = df[
            ((df['pair'].str.contains(m1)) & (df['pair'].str.contains(m2))) |
            ((df['pair'].str.contains(m2)) & (df['pair'].str.contains(m1)))
        ]
        
        if len(row) == 0:
            print(f"❌ Pair {m1} vs {m2} NOT FOUND in CSV")
            all_match = False
            continue
        
        row = row.iloc[0]
        csv_diff = row.get('diff', None)
        csv_p_raw = row.get('p_raw', None)
        csv_p_corr = row.get('p_corr', None)
        csv_sig = row.get('significant', None)
        
        # Compare
        diff_ok = abs(csv_diff - values['diff']) < 0.0001 if csv_diff is not None else False
        p_raw_ok = abs(csv_p_raw - values['p_raw']) < 0.0001 if csv_p_raw is not None else False
        p_corr_ok = abs(csv_p_corr - values['p_corr']) < 0.0001 if csv_p_corr is not None else False
        
        if diff_ok and p_raw_ok and p_corr_ok:
            print(f"✅ {m1} vs {m2}: MATCH")
        else:
            print(f"❌ {m1} vs {m2}: MISMATCH")
            print(f"   Expected: diff={values['diff']:.4f}, p_raw={values['p_raw']:.6f}, p_corr={values['p_corr']:.6f}")
            print(f"   CSV:      diff={csv_diff:.4f}, p_raw={csv_p_raw:.6f}, p_corr={csv_p_corr:.6f}")
            all_match = False
    
    if all_match:
        print("\n✅ ALL PAIRS MATCH!")
        print("   The table in your supervisor's message matches the saved CSV.")
    else:
        print("\n⚠️ Some mismatches found. Check the CSV file.")
        
else:
    print(f"\n❌ CSV file not found at: {CSV_PATH}")
    print("   Please locate the correct file path.")
