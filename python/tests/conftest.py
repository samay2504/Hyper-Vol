from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def sample_frame() -> pd.DataFrame:
    rows = 96
    index = pd.date_range("2024-01-01", periods=rows, freq="D", tz="UTC")
    base = np.linspace(100.0, 120.0, rows)
    noise = np.sin(np.linspace(0.0, 8.0, rows)) * 0.5
    close = base + noise
    open_ = close - 0.25
    high = close + 0.75
    low = close - 0.80
    volume = np.linspace(1_000.0, 2_000.0, rows)
    realized_vol = np.full(rows, 0.12)
    frame = pd.DataFrame(
        {
            "timestamp": index[::-1],
            "open": open_[::-1],
            "high": high[::-1],
            "low": low[::-1],
            "close": close[::-1],
            "volume": volume[::-1],
            "realized_vol": realized_vol[::-1],
        }
    )
    return frame
