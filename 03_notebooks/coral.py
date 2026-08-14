#!/usr/bin/env python3
"""
coral.py
CORAL (CORrelation ALignment) domain adaptation function.
Sun, Feng, and Saenko (2016) - "Return of Frustratingly Easy Domain Adaptation"
"""

import numpy as np
from scipy.linalg import sqrtm

def coral_transform(source, target):
    """
    Align the source features to the target distribution using CORAL.
    
    Parameters:
    -----------
    source : np.ndarray, shape (n_source, d)
        Source domain features (simulation)
    target : np.ndarray, shape (n_target, d)
        Target domain features (real robot)
    
    Returns:
    --------
    source_aligned : np.ndarray, shape (n_source, d)
        Source features aligned to target covariance
    """
    source = source.copy()
    target = target.copy()
    
    # Compute covariance matrices with regularization
    source_cov = np.cov(source.T) + np.eye(source.shape[1]) * 1e-6
    target_cov = np.cov(target.T) + np.eye(target.shape[1]) * 1e-6
    
    # Matrix square roots
    source_cov_sqrt = sqrtm(source_cov)
    target_cov_sqrt = sqrtm(target_cov)
    
    # Handle any numerical issues
    if np.iscomplexobj(source_cov_sqrt):
        source_cov_sqrt = source_cov_sqrt.real
    if np.iscomplexobj(target_cov_sqrt):
        target_cov_sqrt = target_cov_sqrt.real
    
    # Inverse of source covariance square root
    source_cov_inv_sqrt = np.linalg.inv(source_cov_sqrt)
    
    # Transformation matrix: source_cov^{-1/2} @ target_cov^{1/2}
    transform = source_cov_inv_sqrt @ target_cov_sqrt
    
    # Align source features
    source_aligned = source @ transform
    
    return source_aligned
