from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "garman_klass_volatility",
    "lagged_returns",
    "log_returns",
    "parkinson_volatility",
    "rolling_realized_volatility",
]


def log_returns(prices: np.ndarray) -> np.ndarray:
    if prices.ndim != 1:
        raise ValueError("prices must be one-dimensional")
    returns = np.empty_like(prices, dtype=np.float64)
    returns[0] = np.nan
    returns[1:] = np.diff(np.log(prices))
    return returns


def lagged_returns(prices: np.ndarray, *, lags: tuple[int, ...]) -> np.ndarray:
    returns = log_returns(prices)
    features = np.column_stack([np.roll(returns, lag) for lag in lags]).astype(np.float64, copy=False)
    for column_index, lag in enumerate(lags):
        features[:lag, column_index] = np.nan
    return features


def rolling_realized_volatility(returns: np.ndarray, *, window: int, annualization: float = 252.0) -> np.ndarray:
    if returns.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if window <= 0:
        raise ValueError("window must be positive")
    squared = np.square(returns, dtype=np.float64)
    cumulative = np.concatenate(([0.0], np.cumsum(np.nan_to_num(squared, nan=0.0))))
    rolling_sum = cumulative[window:] - cumulative[:-window]
    volatility = np.sqrt(np.maximum(rolling_sum, 0.0) * annualization)
    padding = np.full(window - 1, np.nan, dtype=np.float64)
    return np.concatenate([padding, volatility])


def parkinson_volatility(high: np.ndarray, low: np.ndarray, *, window: int) -> np.ndarray:
    if high.shape != low.shape:
        raise ValueError("high and low must have matching shapes")
    log_ratio = np.log(np.asarray(high, dtype=np.float64) / np.asarray(low, dtype=np.float64))
    estimator = np.square(log_ratio) / (4.0 * np.log(2.0))
    cumulative = np.concatenate(([0.0], np.cumsum(np.nan_to_num(estimator, nan=0.0))))
    rolling_sum = cumulative[window:] - cumulative[:-window]
    volatility = np.sqrt(np.maximum(rolling_sum / window, 0.0))
    return np.concatenate([np.full(window - 1, np.nan, dtype=np.float64), volatility])


def garman_klass_volatility(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    window: int,
) -> np.ndarray:
    log_hl = np.log(np.asarray(high, dtype=np.float64) / np.asarray(low, dtype=np.float64))
    log_co = np.log(np.asarray(close, dtype=np.float64) / np.asarray(open_, dtype=np.float64))
    estimator = 0.5 * np.square(log_hl) - (2.0 * np.log(2.0) - 1.0) * np.square(log_co)
    cumulative = np.concatenate(([0.0], np.cumsum(np.nan_to_num(estimator, nan=0.0))))
    rolling_sum = cumulative[window:] - cumulative[:-window]
    volatility = np.sqrt(np.maximum(rolling_sum / window, 0.0))
    return np.concatenate([np.full(window - 1, np.nan, dtype=np.float64), volatility])


def _rolling_mean_std(values: np.ndarray, *, window: int) -> tuple[np.ndarray, np.ndarray]:
    cumulative = np.concatenate(([0.0], np.cumsum(np.nan_to_num(values, nan=0.0))))
    cumulative_sq = np.concatenate(([0.0], np.cumsum(np.nan_to_num(np.square(values), nan=0.0))))
    count = float(window)
    mean = (cumulative[window:] - cumulative[:-window]) / count
    variance = (cumulative_sq[window:] - cumulative_sq[:-window]) / count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))
    return mean, std


def build_feature_frame(
    frame: pd.DataFrame,
    *,
    price_column: str = "close",
    high_column: str = "high",
    low_column: str = "low",
    open_column: str = "open",
    volume_column: str = "volume",
    return_lags: tuple[int, ...] = (1, 2, 5),
    volatility_windows: tuple[int, ...] = (5, 10, 21),
    annualization: float = 252.0,
    include_range_features: bool = True,
    include_volume_features: bool = True,
) -> pd.DataFrame:
    prices = frame[price_column].to_numpy(dtype=np.float64, copy=False)
    returns = log_returns(prices)
    features = pd.DataFrame(index=frame.index)
    features["log_return"] = returns
    for lag in return_lags:
        features[f"log_return_lag_{lag}"] = np.roll(returns, lag)
        features.loc[: lag - 1, f"log_return_lag_{lag}"] = np.nan
    has_range_inputs = all(column in frame.columns for column in (open_column, high_column, low_column))
    for window in volatility_windows:
        features[f"rv_{window}"] = rolling_realized_volatility(returns, window=window, annualization=annualization)
        if include_range_features and has_range_inputs:
            features[f"parkinson_{window}"] = parkinson_volatility(
                frame[high_column].to_numpy(dtype=np.float64, copy=False),
                frame[low_column].to_numpy(dtype=np.float64, copy=False),
                window=window,
            )
            features[f"gk_{window}"] = garman_klass_volatility(
                frame[open_column].to_numpy(dtype=np.float64, copy=False),
                frame[high_column].to_numpy(dtype=np.float64, copy=False),
                frame[low_column].to_numpy(dtype=np.float64, copy=False),
                frame[price_column].to_numpy(dtype=np.float64, copy=False),
                window=window,
            )
    if include_volume_features and volume_column in frame.columns:
        volume = frame[volume_column].to_numpy(dtype=np.float64, copy=False)
        if len(volume) >= 2:
            window = min(10, len(volume))
            mean, std = _rolling_mean_std(volume, window=window)
            features["volume_rolling_mean"] = np.concatenate([np.full(window - 1, np.nan), mean])
            features["volume_rolling_std"] = np.concatenate([np.full(window - 1, np.nan), std])
    return features
