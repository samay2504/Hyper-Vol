from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vcore.data.sources import BinanceKlineAdapter, GenericTabularAdapter


def test_generic_tabular_adapter_loads_and_validates(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "alpaca_like.parquet"
    sample_frame.to_parquet(path, index=False)
    adapter = GenericTabularAdapter(source_name="alpaca", path=path)
    loaded = adapter.load()
    assert list(loaded.columns) == list(sample_frame.columns)
    assert loaded["timestamp"].is_monotonic_increasing


def test_binance_adapter_loads_headerless_kline_csv(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    frame = sample_frame.sort_values("timestamp").reset_index(drop=True).copy()
    open_time = frame["timestamp"].astype("int64") // 1_000_000
    close_time = open_time + 59_999
    binance = pd.DataFrame(
        {
            0: open_time,
            1: frame["open"].astype(str),
            2: frame["high"].astype(str),
            3: frame["low"].astype(str),
            4: frame["close"].astype(str),
            5: frame["volume"].astype(str),
            6: close_time,
            7: np.linspace(1_000.0, 2_000.0, len(frame)).astype(str),
            8: np.arange(len(frame)),
            9: np.linspace(1.0, 2.0, len(frame)).astype(str),
            10: np.linspace(2.0, 3.0, len(frame)).astype(str),
            11: 0,
        }
    )
    csv_path = tmp_path / "BTCUSDT-1m.csv"
    binance.to_csv(csv_path, index=False, header=False)
    adapter = BinanceKlineAdapter(path=csv_path)
    loaded = adapter.load()
    assert "timestamp" in loaded.columns
    assert "quote_volume" in loaded.columns
    assert loaded["timestamp"].is_monotonic_increasing
