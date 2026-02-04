"""
Metrics for Time Series Forecasting

SYNCHRONIZED with mm-tsflib/utils/metrics.py for benchmark validity.
Note: MSE and MAE are the primary metrics reported in Time-MMD paper.
"""

import numpy as np


def RSE(pred, true):
    """Relative Squared Error"""
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    """Correlation Coefficient (matches mm-tsflib exactly)"""
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    d = np.where(d == 0, 1e-8, d)  # Avoid division by zero
    return (u / d).mean(-1)


def MAE(pred, true):
    """Mean Absolute Error"""
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    """Mean Squared Error"""
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    """Root Mean Squared Error"""
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    """Mean Absolute Percentage Error
    
    Note: mm-tsflib uses raw division (no epsilon).
    We add small epsilon to avoid division by zero.
    """
    return np.mean(np.abs((pred - true) / (true + 1e-8)))


def MSPE(pred, true):
    """Mean Squared Percentage Error
    
    Note: mm-tsflib uses raw division (no epsilon).
    We add small epsilon to avoid division by zero.
    """
    return np.mean(np.square((pred - true) / (true + 1e-8)))


def metric(pred, true):
    """
    Calculate all metrics.
    
    Primary metrics for Time-MMD benchmark: MSE, MAE
    
    Returns:
        mae, mse, rmse, mape, mspe
    """
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe

