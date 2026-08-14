#!/usr/bin/env python3
# verify_cnn_onnx.py
# Explicitly verify CNN-LSTM ONNX output against PyTorch output.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import torch
import numpy as np
import onnxruntime as ort
import os
from cnn_lstm_fusion import CNNLSTMFusion

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
CNN_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds/cnn_lstm_seed_0.pt")
ONNX_PATH = os.path.join(PROJECT_ROOT, "04_models/onnx/cnn_flagship.onnx")

print("[1] Loading models...")
# Load PyTorch model
pt_model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5)
pt_model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location='cpu'))
pt_model.eval()

# Load ONNX model
onnx_sess = ort.InferenceSession(ONNX_PATH, providers=['CPUExecutionProvider'])

# Create dummy input
dummy_seq = torch.randn(1, 125, 30)
dummy_fus = torch.randn(1, 30)

print("\n[2] Running inference on both models...")
# PyTorch inference
with torch.no_grad():
    pt_out = pt_model(dummy_seq, dummy_fus).numpy()

# ONNX inference
onnx_out = onnx_sess.run(None, {'input_seq': dummy_seq.numpy(), 'input_fusion': dummy_fus.numpy()})[0]

print("\n[3] Verification Results:")
print(f"   PyTorch output: {pt_out[0]}")
print(f"   ONNX output:    {onnx_out[0]}")

diff = np.max(np.abs(pt_out - onnx_out))
print(f"\n   Max Absolute Difference: {diff:.2e}")

if diff < 1e-5:
    print("   ✅ VERIFIED: ONNX output matches PyTorch within 1e-5 tolerance.")
else:
    print("   ⚠️ WARNING: ONNX output differs significantly from PyTorch.")
