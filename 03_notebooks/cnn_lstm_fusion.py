#!/usr/bin/env python3
# cnn_lstm_fusion.py – CNN-LSTM with controller-signal fusion (novel contribution)
# Stream 1: raw 30-channel, 125-timestep sequence -> Conv1D x2 -> LSTM
# Stream 2: hand-crafted controller-residual (tracking_error) features -> straight through
# Fusion: concatenate at the bottleneck -> FC -> Softmax (5 classes)
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import torch
import torch.nn as nn

class CNNLSTMFusion(nn.Module):
    def __init__(self, n_channels=30, n_fusion_features=30, n_classes=5,
                 lstm_hidden=128, lstm_dropout=0.3):
        super().__init__()

        # --- Stream 1: raw signal branch ---
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.relu = nn.ReLU()

        self.lstm = nn.LSTM(input_size=64, hidden_size=lstm_hidden,
                            batch_first=True, dropout=lstm_dropout, num_layers=1)

        # --- Stream 2: controller-signal fusion branch (novel contribution) ---
        # Takes the 30 tracking_error features (RMS, std, max_abs, kurtosis, ratio)
        self.fusion_proj = nn.Linear(n_fusion_features, 32)

        # --- Classification head, after concatenation ---
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )

    def forward(self, x_seq, x_fusion):
        # x_seq: (batch, 125, 30) -> (batch, 30, 125) for Conv1d (channels-first)
        x = x_seq.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        # x: (batch, 64, T') -> (batch, T', 64) for LSTM (batch_first)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        cnn_lstm_out = h_n[-1]                    # (batch, lstm_hidden)

        fusion_out = self.relu(self.fusion_proj(x_fusion))  # (batch, 32)

        combined = torch.cat([cnn_lstm_out, fusion_out], dim=1)
        return self.classifier(combined)
