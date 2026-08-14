#!/usr/bin/env python3
# diagnose_drift_inversion.py
# Determine why drift windows are skewed toward real robot data.
# Checks: cycle duration (windows/file) vs collection count (n_files).
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

print("="*70)
print("DIAGNOSING DRIFT INVERSION")
print("="*70)

# ------------------------------------------------------------------
# 1. LOAD THE COMBINED FEATURE MATRIX
# ------------------------------------------------------------------
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

print("\n[1] Loading combined feature matrix...")
df = pd.read_parquet(FEATURES_PATH)
print(f"   Total rows: {len(df):,}")

# ------------------------------------------------------------------
# 2. FILTER TO DRIFT ONLY
# ------------------------------------------------------------------
print("\n[2] Filtering to drift fault type...")
drift = df[df["fault_type"] == "drift"]
print(f"   Drift windows: {len(drift):,}")

# ------------------------------------------------------------------
# 3. DETERMINE THE FILE/SEVERITY IDENTIFIER COLUMN
# ------------------------------------------------------------------
print("\n[3] Checking for file/cycle identifier column...")

# Common column names for file/cycle identifiers
possible_id_cols = ["source_file", "file_id", "filename", "recording_id", "cycle_id", "file"]

id_col = None
for col in possible_id_cols:
    if col in drift.columns:
        id_col = col
        print(f"   ✅ Found identifier column: '{col}'")
        break

if id_col is None:
    print("   ⚠️ No explicit file ID column found. Creating one from source and severity...")
    # Create a synthetic file ID from source + severity + a running index
    drift = drift.copy()
    drift["file_id"] = drift["source"] + "_" + drift["severity"].astype(str)
    id_col = "file_id"
    print(f"   ✅ Created synthetic file_id")

# ------------------------------------------------------------------
# 4. GROUP BY SOURCE AND ANALYSE WINDOWS PER FILE
# ------------------------------------------------------------------
print("\n[4] Analysing drift windows per file by source...")

summary = (
    drift.groupby("source")[id_col]
    .agg(n_windows="count", n_files="nunique")
    .assign(windows_per_file=lambda d: d["n_windows"] / d["n_files"])
)

print("\n" + summary.to_string())

# ------------------------------------------------------------------
# 5. INTERPRETATION
# ------------------------------------------------------------------
print("\n[5] Interpretation:")

sim_windows = summary.loc['simulation_downsampled', 'n_windows']
real_windows = summary.loc['real_ur5_rtde', 'n_windows']
sim_files = summary.loc['simulation_downsampled', 'n_files']
real_files = summary.loc['real_ur5_rtde', 'n_files']
sim_wpf = summary.loc['simulation_downsampled', 'windows_per_file']
real_wpf = summary.loc['real_ur5_rtde', 'windows_per_file']

print(f"\n   Simulation drift: {sim_windows} windows, {sim_files} files, {sim_wpf:.1f} windows/file")
print(f"   Real drift:       {real_windows} windows, {real_files} files, {real_wpf:.1f} windows/file")

# Determine the explanation
if real_wpf > 1.5 * sim_wpf and real_files <= sim_files:
    print("\n   ✅ EXPLANATION: Duration-driven (real cycles are longer/slower)")
    print("      → real drift has significantly more windows per file than simulation")
    explanation = "duration"
elif real_files > 1.5 * sim_files and abs(real_wpf - sim_wpf) < 0.5:
    print("\n   ✅ EXPLANATION: Collection-driven (more real cycles collected)")
    print("      → real drift has significantly more files than simulation")
    explanation = "collection"
elif real_wpf > 1.5 * sim_wpf and real_files > 1.5 * sim_files:
    print("\n   ✅ EXPLANATION: Both factors (duration and collection count)")
    explanation = "both"
else:
    print("\n   ⚠️ Mixed/uncertain pattern — inspect numbers manually")
    explanation = "uncertain"

# ------------------------------------------------------------------
# 6. COMPARE WITH TABLE 4.2 EXPECTATIONS
# ------------------------------------------------------------------
print("\n[6] Comparison with Table 4.2 expectations...")
print(f"   Table 4.2 expects 201 simulation drift files (67 × 3 severities)")
print(f"   Actual simulation drift files: {sim_files}")
print(f"   Difference: {sim_files - 201} ({'+' if sim_files > 201 else ''}{sim_files - 201})")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"""
Drift windows: {len(drift):,}
- Simulation: {sim_windows:,} ({sim_files} files, {sim_wpf:.1f} windows/file)
- Real:       {real_windows:,} ({real_files} files, {real_wpf:.1f} windows/file)

Explanation: {explanation}
""")

print("="*70)
print("✅ DIAGNOSIS COMPLETE")
