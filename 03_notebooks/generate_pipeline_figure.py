#!/usr/bin/env python3
# generate_pipeline_figure.py
# Generates Figure 3.1: Full system pipeline for real-time UR5 fault detection.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
OUTPUT_FIG = os.path.join(PROJECT_ROOT, "05_results/Figure_3_1_pipeline.png")

# Create figure
fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Define colors
color_phase1 = '#E8F2FC' # Light Blue
color_phase2 = '#F8F9FC' # Light Gray
color_phase3 = '#E8F7EE' # Light Green (Novel)
color_phase4 = '#FEF3C7' # Light Amber (Flagship)
color_phase5 = '#EDE9FE' # Light Purple (Deployment)
border_color = '#0B3D6B'

# Helper function to draw a phase box
def draw_phase(ax, x, y, width, height, title, items, color):
    # Draw main box
    box = patches.FancyBboxPatch((x, y), width, height, 
                                 boxstyle="round,pad=0.1", 
                                 linewidth=2, 
                                 edgecolor=border_color, 
                                 facecolor=color)
    ax.add_patch(box)
    
    # Draw title bar
    title_box = patches.FancyBboxPatch((x, y + height - 0.6), width, 0.6, 
                                       boxstyle="round,pad=0.1", 
                                       linewidth=0, 
                                       facecolor=border_color)
    ax.add_patch(title_box)
    
    # Add title text
    ax.text(x + width/2, y + height - 0.3, title, 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Add items text
    items_text = "\n".join(items)
    ax.text(x + width/2, y + (height - 0.6)/2, items_text, 
            ha='center', va='center', fontsize=9, color='#333333')

# Helper function to draw arrows
def draw_arrow(ax, x_start, y_start, x_end, y_end):
    arrow = FancyArrowPatch((x_start, y_start), (x_end, y_end),
                            arrowstyle='->', mutation_scale=25, 
                            linewidth=2, color='#1A6EBF')
    ax.add_patch(arrow)

# 1. Phase 1: Simulation Environment
draw_phase(ax, 0.2, 3.5, 1.8, 4.5, "Phase 1:\nSimulation Env.", 
           ["Gazebo Harmonic", "ROS2 Jazzy", "UR5e URDF/XACRO", "IMU & F/T Sensors", "4 Fault Types x 3 Severities"], 
           color_phase1)

# 2. Phase 2: Data Collection
draw_phase(ax, 2.3, 3.5, 1.8, 4.5, "Phase 2:\nData Collection", 
           ["1,344 Sim Files (~500Hz)", "665 Real UR5e Files (125Hz)", "RTDE Pipeline", "HDF5 Logging", "Event-Driven Sync"], 
           color_phase2)

# 3. Phase 3: Feature Engineering
draw_phase(ax, 4.4, 3.5, 1.8, 4.5, "Phase 3:\nFeature Eng.", 
           ["144 Features (4 Families)", "Time & Frequency Domain", "End-Effector Pose", "NOVEL: Tracking Error (te)", "Domain-Scale Correction"], 
           color_phase3)

# 4. Phase 4: ML Benchmark
draw_phase(ax, 6.5, 3.5, 1.8, 4.5, "Phase 4:\nML Benchmark", 
           ["Classical (RF, SVM, k-NN, XGB)", "Deep (CNN-LSTM, LSTM-Only)", "Stat. Validation (10 seeds)", "FLAGSHIP: Ensemble", "(XGB + CNN-LSTM, F1=0.848)"], 
           color_phase4)

# 5. Phase 5: Pred. Maintenance & Deploy
draw_phase(ax, 8.6, 3.5, 1.2, 4.5, "Phase 5:\nPred. Maint. & Deploy", 
           ["Health Index (HI)", "RUL Estimation", "SHAP Explainability", "REAL-TIME: ONNX", "Latency: 6.10 ms"], 
           color_phase5)

# Draw arrows between phases
arrow_y = 5.75
draw_arrow(ax, 2.0, arrow_y, 2.3, arrow_y)
draw_arrow(ax, 4.1, arrow_y, 4.4, arrow_y)
draw_arrow(ax, 6.2, arrow_y, 6.5, arrow_y)
draw_arrow(ax, 8.3, arrow_y, 8.6, arrow_y)

# Add bottom footnote
ax.text(5.0, 2.5, "Combined Sim + Real Dataset: 2,009 HDF5 files  →  144-Feature Pipeline (Unified 125 Hz)", 
        ha='center', va='center', fontsize=12, fontweight='bold', color='#0B3D6B',
        bbox=dict(boxstyle="round,pad=0.5", facecolor='#E2E6F0', edgecolor='#0B3D6B', linewidth=1.5))

# Add Legend
legend_y = 1.5
ax.text(2.0, legend_y, "█ Novel Contribution", color='#1A7A4A', fontsize=10, fontweight='bold', ha='center')
ax.text(5.0, legend_y, "█ Flagship Model", color='#92400E', fontsize=10, fontweight='bold', ha='center')
ax.text(8.0, legend_y, "█ Real-Time Deployment", color='#5B21B6', fontsize=10, fontweight='bold', ha='center')

# Set title
ax.set_title("Figure 3.1: Full System Pipeline for Real-Time UR5 Fault Detection", 
             fontsize=16, fontweight='bold', pad=20, color='#0B3D6B')

# Save figure
plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ Figure saved to {OUTPUT_FIG}")
