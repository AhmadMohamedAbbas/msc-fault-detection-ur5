#!/usr/bin/env python3
# check_rf_model.py
# Diagnostic script to check which RF model is loaded.

import joblib
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
RF_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/rf_baseline.joblib")

print("="*70)
print("RANDOM FOREST MODEL DIAGNOSTIC")
print("="*70)

print(f"\nFile path: {RF_MODEL_PATH}")
print(f"File exists: {os.path.exists(RF_MODEL_PATH)}")

if os.path.exists(RF_MODEL_PATH):
    rf_model = joblib.load(RF_MODEL_PATH)
    print(f"\nModel type: {type(rf_model)}")
    print(f"Model classes: {rf_model.classes_}")
    print(f"Number of classes: {len(rf_model.classes_)}")
    print(f"Number of estimators: {rf_model.n_estimators}")
    print(f"Random state: {rf_model.random_state}")
    
    # Check if this is the 5-class model (should have 5 classes)
    if len(rf_model.classes_) == 5:
        print("\n✅ This is a 5-class model (correct)")
    else:
        print(f"\n❌ This has {len(rf_model.classes_)} classes – should be 5!")
        
    # Check if classes match expected order
    expected = ['contact', 'drift', 'friction', 'none', 'payload']
    if list(rf_model.classes_) == expected:
        print("✅ Class order matches expected")
    else:
        print(f"❌ Class order mismatch! Found: {list(rf_model.classes_)}")
        print(f"   Expected: {expected}")
else:
    print("❌ Model file not found!")
