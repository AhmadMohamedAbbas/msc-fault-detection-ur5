#!/usr/bin/env python3
# check_feature_consistency.py
# Compare feature sets between current parquet and old CSV files.

import pandas as pd
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("="*70)
print("FEATURE SET CONSISTENCY CHECK")
print("="*70)

# Load current parquet
df = pd.read_parquet(FEATURES_PATH)
current = set(c for c in df.columns if c not in ['label','fault_type','severity','source','source_file'])
print(f"Current parquet features: {len(current)}")

# Check ANOVA CSV
anova_path = os.path.join(PROJECT_ROOT, "05_results/anova_simulation_144_features_final.csv")
if os.path.exists(anova_path):
    anova_df = pd.read_csv(anova_path)
    anova_features = set(anova_df["feature"])
    print(f"ANOVA CSV features: {len(anova_features)}")
    missing_from_anova = current - anova_features
    extra_in_anova = anova_features - current
    print(f"\nIn current parquet but NOT in ANOVA CSV ({len(missing_from_anova)}):")
    if missing_from_anova:
        for f in sorted(missing_from_anova)[:15]:
            print(f"   {f}")
        if len(missing_from_anova) > 15:
            print(f"   ... and {len(missing_from_anova)-15} more")
    else:
        print("   ✅ None")
    print(f"\nIn ANOVA CSV but NOT in current parquet ({len(extra_in_anova)}):")
    if extra_in_anova:
        for f in sorted(extra_in_anova)[:15]:
            print(f"   {f}")
        if len(extra_in_anova) > 15:
            print(f"   ... and {len(extra_in_anova)-15} more")
    else:
        print("   ✅ None")
else:
    print("ANOVA CSV not found")

# Also check RF importance CSV (if exists)
rf_imp_path = os.path.join(PROJECT_ROOT, "05_results/rf_feature_importance_corrected.csv")
if os.path.exists(rf_imp_path):
    rf_df = pd.read_csv(rf_imp_path)
    rf_features = set(rf_df["feature"])
    print(f"\nRF importance CSV features: {len(rf_features)}")
    missing_from_rf = current - rf_features
    print(f"Missing from RF CSV: {len(missing_from_rf)}")
    if missing_from_rf:
        for f in sorted(missing_from_rf)[:10]:
            print(f"   {f}")
else:
    print("\nRF importance CSV not found")

print("\n✅ Consistency check complete.")
