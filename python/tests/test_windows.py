from __future__ import annotations

import numpy as np

from vcore.data.windows import build_sequence_windows, rolling_window_indices


def test_rolling_window_indices_are_causal() -> None:
    windows = rolling_window_indices(10, sequence_length=4, horizon=2)
    assert windows[0].start == 0
    assert windows[0].stop == 4
    assert windows[0].target_index == 5
    assert windows[-1].target_index == 9


def test_build_sequence_windows_shapes() -> None:
    features = np.arange(60, dtype=np.float64).reshape(10, 6)
    targets = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    x, y, indices = build_sequence_windows(features, targets, sequence_length=4, horizon=2)
    assert x.shape == (5, 4, 6)
    assert y.shape == (5,)
    assert indices.tolist() == [5, 6, 7, 8, 9]
