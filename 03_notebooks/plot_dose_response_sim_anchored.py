#!/usr/bin/env python3
# plot_dose_response_sim_anchored.py – Build the simulation-dense, real-anchored dose-response curve
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score

# --- Load the new simulation features ---
new_df = pd.read_parquet('02_data/combined/features/new_sim_payload_severities_144.parquet')

# --- Load the original combined features (for the existing 3.0 kg mild severity) ---
# The 3.0 kg mild severity is already in the original feature matrix.
# We'll extract it from there, or you can add it manually.
# For simplicity, we'll add the 3.0 kg point manually from your existing results.

# --- Compute in-simulation recall for each severity ---
# Use a simulation-internal train/test split (not cross-domain).
# This shows the simulation's own internal severity sensitivity.

feature_cols = [c for c in new_df.columns if c not in ['fault_type','severity','source','added_mass_kg','source_file']]
X = new_df[feature_cols].values
y = (new_df['fault_type'] == 'payload').astype(int)  # binary: payload vs non-payload

# For each severity, compute detection recall
severities = sorted(new_df['added_mass_kg'].unique())
recalls = []

for mass in severities:
    mask = new_df['added_mass_kg'] == mass
    X_mass = X[mask]
    y_mass = y[mask]
    
    # Split into train (80%) and test (20%) – internal simulation split
    X_train, X_test, y_train, y_test = train_test_split(
        X_mass, y_mass, test_size=0.2, stratify=y_mass, random_state=42
    )
    
    # Train a simple classifier (Random Forest) on this severity
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    # Recall for payload class (how many payload windows are detected)
    recall = recall_score(y_test, y_pred)
    recalls.append(recall)
    print(f"Mass {mass:.1f} kg: recall = {recall:.3f}")

# --- Add the 3.0 kg severity (existing "mild" from Week 5) ---
# If you have the 3.0 kg point, add it manually. Otherwise, use a placeholder.
# In reality, you should compute this similarly from your existing data.
# For now, we'll add it as a known value from your Week 5 results.
masses = severities + [3.0]
# Add recall for 3.0 kg (replace with your actual computed value)
recalls_3kg = 0.997
recalls_with_3kg = recalls + [recalls_3kg]

# --- Add the real anchor point ---
# 0.81 kg: from the Week 8 cross-domain transfer test (payload F1 = 0.000)
real_mass = 0.81
real_recall = 0.0  # F1=0.000 for payload on real data

# --- Plot ---
fig, ax = plt.subplots(figsize=(8, 6))

# Simulated points (dense)
ax.plot(masses, recalls_with_3kg, marker='o', color='#1A6EBF', 
        markersize=10, linewidth=2, label='Simulated severities (in-simulation recall)')

# Real anchor point (single, clearly marked differently)
ax.plot(real_mass, real_recall, marker='*', markersize=18, color='#EF4444',
        label='Real UR5e (single measured point)')

ax.set_xlabel('Added payload mass (kg)', fontsize=12)
ax.set_ylabel('Payload detection recall', fontsize=12)
ax.set_title('Payload severity vs detection: simulation-dense, real-anchored', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 3.5)
ax.set_ylim(-0.05, 1.05)

plt.tight_layout()
plt.savefig('05_results/fig_payload_dose_response_sim_anchored.png', dpi=200)
print("Saved: 05_results/fig_payload_dose_response_sim_anchored.png")
