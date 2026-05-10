from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SequenceWindow", "build_sequence_windows", "rolling_window_indices"]


@dataclass(slots=True, frozen=True)
class SequenceWindow:
    start: int
    stop: int
    target_index: int


def rolling_window_indices(row_count: int, *, sequence_length: int, horizon: int) -> list[SequenceWindow]:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    stop_limit = row_count - sequence_length - horizon + 1
    if stop_limit <= 0:
        raise ValueError("not enough rows to build a causal window")
    return [
        SequenceWindow(start=index, stop=index + sequence_length, target_index=index + sequence_length + horizon - 1)
        for index in range(stop_limit)
    ]


def build_sequence_windows(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    sequence_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if features.ndim != 2:
        raise ValueError("features must be a 2D array")
    if targets.ndim != 1:
        raise ValueError("targets must be a 1D array")
    windows = rolling_window_indices(features.shape[0], sequence_length=sequence_length, horizon=horizon)
    feature_windows = np.empty((len(windows), sequence_length, features.shape[1]), dtype=np.float32)
    target_values = np.empty((len(windows),), dtype=np.float32)
    target_indices = np.empty((len(windows),), dtype=np.int64)
    for position, window in enumerate(windows):
        feature_windows[position] = features[window.start:window.stop]
        target_values[position] = targets[window.target_index]
        target_indices[position] = window.target_index
    return feature_windows, target_values, target_indices
