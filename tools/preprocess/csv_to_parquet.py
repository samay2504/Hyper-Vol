"""
Convert CSV inputs to a Parquet training frame.

This script understands Binance spot kline CSVs and can derive a realized-volatility
training target from close-to-close log returns.

Usage:
  python tools/preprocess/csv_to_parquet.py \
    --input data/binance/BTCUSDT/202401/BTCUSDT-1m-2024-01.csv \
    --out data/parquet/BTCUSDT-1m-2024-01.parquet \
    --schema binance-kline \
    --target-window 30
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_DIR = REPO_ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from vcore.features.volatility import log_returns, rolling_realized_volatility

BINANCE_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "ignore",
]


def _read_csv(path: str, schema: str) -> pd.DataFrame:
    if schema == "binance-kline":
        return pd.read_csv(path, header=None, names=BINANCE_KLINE_COLUMNS)
    return pd.read_csv(path)


def _normalize_binance_kline(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized["timestamp"] = pd.to_datetime(normalized["open_time"], unit="ms", utc=True)
    normalized = normalized.drop(columns=["open_time", "close_time", "ignore"], errors="ignore")
    normalized = normalized.rename(
        columns={
            "quote_asset_volume": "quote_volume",
            "number_of_trades": "trade_count",
            "taker_buy_base_asset_volume": "taker_buy_base_volume",
            "taker_buy_quote_asset_volume": "taker_buy_quote_volume",
        }
    )
    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ]
    for column in numeric_columns:
        if column in normalized.columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    normalized = normalized.sort_values("timestamp").reset_index(drop=True)
    return normalized


def _derive_realized_vol(frame: pd.DataFrame, *, target_window: int, annualization: float) -> pd.Series:
    returns = log_returns(frame["close"].to_numpy(dtype=np.float64, copy=False))
    target = rolling_realized_volatility(returns, window=target_window, annualization=annualization)
    return pd.Series(target, index=frame.index, name="realized_vol")


def convert(paths: list[str], out_path: str, *, schema: str, target_window: int, annualization: float) -> None:
    frames = []
    for path in paths:
        print(f"Reading {path}")
        frame = _read_csv(path, schema)
        if schema == "binance-kline":
            frame = _normalize_binance_kline(frame)
        frames.append(frame)
    if not frames:
        raise SystemExit("No files read")

    combined = pd.concat(frames, ignore_index=True)
    if "timestamp" in combined.columns:
        combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True, errors="coerce")
    else:
        combined["timestamp"] = pd.to_datetime(combined.iloc[:, 0], utc=True, errors="coerce")

    if "realized_vol" not in combined.columns:
        combined["realized_vol"] = _derive_realized_vol(
            combined,
            target_window=target_window,
            annualization=annualization,
        )

    combined = combined.dropna(subset=["timestamp", "realized_vol"]).reset_index(drop=True)
    print(f"Writing {out_path}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    combined.to_parquet(out_path, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--schema", default="auto", choices=["auto", "binance-kline"])
    parser.add_argument("--target-window", type=int, default=30)
    parser.add_argument("--annualization", type=float, default=252.0)
    args = parser.parse_args(argv)

    paths: list[str] = []
    for item in args.input:
        expanded = glob.glob(item)
        if expanded:
            paths.extend(expanded)
        elif Path(item).exists():
            paths.append(item)
    if not paths:
        raise SystemExit("No input files matched")

    convert(
        paths,
        args.out,
        schema=args.schema,
        target_window=args.target_window,
        annualization=args.annualization,
    )


if __name__ == "__main__":
    raise SystemExit(main())
