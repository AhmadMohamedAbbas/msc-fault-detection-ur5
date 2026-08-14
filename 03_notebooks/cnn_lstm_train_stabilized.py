#!/usr/bin/env python3
# cnn_lstm_train_stabilized.py
# Shared training function for stabilized CNN-LSTM
# Single source of truth – used by all scripts
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score

def train_cnn_lstm_stabilized(
    model,
    train_loader,
    val_loader,
    device,
    epochs=60,
    patience=10,
    lr=5e-4,
    weight_decay=1e-4,
    clip_norm=1.0,
    verbose=False
):
    """
    Stabilized training loop for CNN-LSTM.
    Parameters:
        model: PyTorch model
        train_loader: DataLoader for training
        val_loader: DataLoader for validation (used for early stopping)
        device: 'cuda' or 'cpu'
        epochs: max epochs
        patience: early stopping patience
        lr: learning rate (5e-4 default)
        weight_decay: weight decay (1e-4 default)
        clip_norm: gradient clipping norm (1.0 default)
        verbose: print progress
    Returns:
        model: trained model (best validation checkpoint)
        best_val_f1: best validation F1
        best_val_loss: best validation loss
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    best_val_f1 = 0.0
    best_val_loss = float('inf')
    best_state = None
    counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for x_seq, x_fus, y in train_loader:
            x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x_seq, x_fus)
            loss = criterion(out, y)
            loss.backward()
            # Gradient clipping (stabilization)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x_seq, x_fus, y in val_loader:
                x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
                out = model(x_seq, x_fus)
                loss = criterion(out, y)
                val_loss += loss.item()
                preds = out.argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.cpu().numpy())
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_f1 = f1_score(all_labels, all_preds, average='macro')
        
        # Step scheduler
        scheduler.step()
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_val_f1 = val_f1
            best_state = model.state_dict().copy()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
        
        if verbose and ((epoch + 1) % 20 == 0 or epoch == 0):
            print(f"   Epoch {epoch+1}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, val_f1={val_f1:.4f}")
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, best_val_f1, best_val_loss
