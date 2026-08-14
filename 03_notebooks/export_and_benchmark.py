#!/usr/bin/env python3
# export_and_benchmark.py (NATIVE API FIX)
# Export flagship ensemble (XGBoost + CNN-LSTM) to ONNX and benchmark latency.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import torch
import time
import joblib
import os
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
CNN_MODEL_DIR = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")

ONNX_DIR = os.path.join(PROJECT_ROOT, "04_models/onnx")
os.makedirs(ONNX_DIR, exist_ok=True)
XGB_ONNX_PATH = os.path.join(ONNX_DIR, "xgb_flagship.onnx")
CNN_ONNX_PATH = os.path.join(ONNX_DIR, "cnn_flagship.onnx")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD MODELS
# ------------------------------------------------------------
print("\n[1] Loading flagship models...")

xgb_wrapper = joblib.load(XGB_MODEL_PATH)

# FIX: Extract the native booster to bypass sklearn wrapper version errors
xgb_booster = xgb_wrapper.get_booster()
print("   ✅ XGBoost loaded (Native Booster)")

scaler = joblib.load(SCALER_PATH)
print("   ✅ Scaler loaded")

print("   Loading CNN-LSTM models (10 seeds)...")
cnn_models = []
for seed in range(10):
    model_path = os.path.join(CNN_MODEL_DIR, f"cnn_lstm_seed_{seed}.pt")
    if os.path.exists(model_path):
        model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        cnn_models.append(model)
print(f"   ✅ Loaded {len(cnn_models)} CNN-LSTM models")

# ------------------------------------------------------------
# 3. CREATE DUMMY INPUT FOR EXPORT
# ------------------------------------------------------------
print("\n[2] Creating dummy inputs...")
dummy_seq = torch.randn(1, 125, 30).to(DEVICE)
dummy_fusion = torch.randn(1, 30).to(DEVICE)

# ------------------------------------------------------------
# 4. EXPORT XGBoost TO ONNX (Optional, with fallback)
# ------------------------------------------------------------
print("\n[3] Exporting XGBoost to ONNX...")
HAS_XGB_ONNX = False
try:
    import onnxmltools
    from onnxmltools.convert.xgboost import convert as convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType
    
    # Patch wrapper just for the conversion tool
    xgb_wrapper.use_label_encoder = False
    xgb_wrapper.gpu_id = -1
    
    initial_type = [('input', FloatTensorType([None, 144]))]
    onnx_xgb_model = convert_xgboost(xgb_wrapper, initial_types=initial_type)
    onnxmltools.utils.save_model(onnx_xgb_model, XGB_ONNX_PATH)
    print(f"   ✅ XGBoost exported to {XGB_ONNX_PATH}")
    HAS_XGB_ONNX = True
except Exception as e:
    print(f"   ⚠️ XGBoost ONNX export skipped (Version conflict: {e})")
    print("      Will use native XGBoost (.json) for benchmark, which is standard for edge deployment.")

# ------------------------------------------------------------
# 5. EXPORT CNN-LSTM TO ONNX
# ------------------------------------------------------------
print("\n[4] Exporting CNN-LSTM to ONNX...")

try:
    cnn_model_export = cnn_models[0].to('cpu')
    dynamic_axes = {
        'input_seq': {0: 'batch_size'},
        'input_fusion': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
    
    torch.onnx.export(
        cnn_model_export,
        (dummy_seq.cpu(), dummy_fusion.cpu()),
        CNN_ONNX_PATH,
        input_names=['input_seq', 'input_fusion'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
        verbose=False,
        dynamo=False
    )
    print(f"   ✅ CNN-LSTM exported to {CNN_ONNX_PATH}")
except Exception as e:
    print(f"   ⚠️ CNN-LSTM ONNX export failed: {e}")

# ------------------------------------------------------------
# 6. VERIFY ONNX OUTPUT
# ------------------------------------------------------------
print("\n[5] Verifying outputs...")

X_test_sample = np.random.randn(1, 144).astype(np.float32)
X_test_scaled = scaler.transform(X_test_sample)

# Native XGBoost prediction
dmat = xgb.DMatrix(X_test_scaled)
xgb_orig = xgb_booster.predict(dmat)[0]

if HAS_XGB_ONNX:
    try:
        import onnxruntime as ort
        xgb_session = ort.InferenceSession(XGB_ONNX_PATH)
        xgb_input_name = xgb_session.get_inputs()[0].name
        xgb_onnx_output = xgb_session.run(None, {xgb_input_name: X_test_scaled.astype(np.float32)})[0][0]
        
        diff = np.max(np.abs(xgb_orig - xgb_onnx_output))
        if diff < 1e-5:
            print(f"   ✅ XGBoost ONNX matches original (diff={diff:.2e})")
        else:
            print(f"   ⚠️ XGBoost ONNX differs (diff={diff:.2e})")
    except Exception as e:
        print(f"   ⚠️ XGBoost ONNX verification failed: {e}")

# ------------------------------------------------------------
# 7. LATENCY BENCHMARK
# ------------------------------------------------------------
print("\n[6] Running latency benchmark...")

def xgb_predict(X):
    X_scaled = scaler.transform(X)
    dmatrix = xgb.DMatrix(X_scaled)
    return xgb_booster.predict(dmatrix)

def cnn_predict(seq, fusion):
    probs = []
    with torch.no_grad():
        for model in cnn_models:
            model = model.to(DEVICE)
            out = model(seq, fusion)
            prob = torch.softmax(out, dim=1).cpu().numpy()
            probs.append(prob)
    return np.mean(probs, axis=0)

def ensemble_predict(X, seq, fusion):
    xgb_proba = xgb_predict(X)
    cnn_proba = cnn_predict(seq, fusion)
    return 0.5 * xgb_proba + 0.5 * cnn_proba

N_RUNS = 1000
WARMUP = 100

X_test_bench = np.random.randn(N_RUNS + WARMUP, 144).astype(np.float32)
seq_test_bench = torch.randn(N_RUNS + WARMUP, 125, 30).to(DEVICE)
fusion_test_bench = torch.randn(N_RUNS + WARMUP, 30).to(DEVICE)

print(f"\n   Benchmarking {N_RUNS} iterations (batch size=1)...")

times_xgb = []
for i in range(N_RUNS + WARMUP):
    start = time.perf_counter()
    _ = xgb_predict(X_test_bench[i:i+1])
    end = time.perf_counter()
    if i >= WARMUP:
        times_xgb.append((end - start) * 1000)

times_cnn = []
for i in range(N_RUNS + WARMUP):
    start = time.perf_counter()
    _ = cnn_predict(seq_test_bench[i:i+1], fusion_test_bench[i:i+1])
    end = time.perf_counter()
    if i >= WARMUP:
        times_cnn.append((end - start) * 1000)

times_ensemble = []
for i in range(N_RUNS + WARMUP):
    start = time.perf_counter()
    _ = ensemble_predict(X_test_bench[i:i+1], seq_test_bench[i:i+1], fusion_test_bench[i:i+1])
    end = time.perf_counter()
    if i >= WARMUP:
        times_ensemble.append((end - start) * 1000)

# ------------------------------------------------------------
# 8. PRINT RESULTS
# ------------------------------------------------------------
print("\n" + "="*70)
print("LATENCY BENCHMARK RESULTS (batch size=1, 1000 iterations)")
print("="*70)

def print_stats(name, times):
    times_sorted = sorted(times)
    mean = np.mean(times_sorted)
    p50 = times_sorted[int(0.50 * len(times_sorted))]
    p95 = times_sorted[int(0.95 * len(times_sorted))]
    p99 = times_sorted[int(0.99 * len(times_sorted))]
    
    print(f"\n{name}:")
    print(f"   Mean:   {mean:.2f} ms")
    print(f"   P50:    {p50:.2f} ms")
    print(f"   P95:    {p95:.2f} ms")
    print(f"   P99:    {p99:.2f} ms")
    return {'mean': mean, 'p50': p50, 'p95': p95, 'p99': p99}

xgb_stats = print_stats("XGBoost (Native)", times_xgb)
cnn_stats = print_stats("CNN-LSTM (PyTorch)", times_cnn)
ensemble_stats = print_stats("Ensemble", times_ensemble)

print("\n" + "="*70)
print("REAL-TIME COMPLIANCE CHECK")
print("="*70)

if ensemble_stats['mean'] < 100:
    print(f"\n   ✅ Ensemble meets real-time requirement (<100ms)")
    print(f"      Mean: {ensemble_stats['mean']:.2f}ms < 100ms")
else:
    print(f"\n   ⚠️ Ensemble does NOT meet real-time requirement")
    print(f"      Mean: {ensemble_stats['mean']:.2f}ms > 100ms")

# ------------------------------------------------------------
# 9. SAVE RESULTS
# ------------------------------------------------------------
print("\n[7] Saving benchmark results...")
results = {
    'Model': ['XGBoost (Native)', 'CNN-LSTM (PyTorch)', 'Ensemble'],
    'Mean (ms)': [xgb_stats['mean'], cnn_stats['mean'], ensemble_stats['mean']],
    'P50 (ms)': [xgb_stats['p50'], cnn_stats['p50'], ensemble_stats['p50']],
    'P95 (ms)': [xgb_stats['p95'], cnn_stats['p95'], ensemble_stats['p95']],
    'P99 (ms)': [xgb_stats['p99'], cnn_stats['p99'], ensemble_stats['p99']],
}
df_results = pd.DataFrame(results)
df_results.to_csv(os.path.join(PROJECT_ROOT, "05_results/onnx_latency_benchmark.csv"), index=False)

print("   ✅ Results saved to 05_results/onnx_latency_benchmark.csv")
print("\n✅ ONNX EXPORT AND BENCHMARK COMPLETE")
