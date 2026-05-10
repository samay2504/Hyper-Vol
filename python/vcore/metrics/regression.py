from __future__ import annotations

import numpy as np

__all__ = ["mae", "mape", "rmse"]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(y_true) - np.asarray(y_pred)))))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    mask = truth != 0.0
    if not np.any(mask):
        raise ValueError("MAPE is undefined when all truth values are zero")
    return float(np.mean(np.abs((truth[mask] - prediction[mask]) / truth[mask])))
