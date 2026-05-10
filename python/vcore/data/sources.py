from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pandas as pd

from vcore.config import SourceConfig
from vcore.data.io import validate_timeseries_frame

__all__ = [
    "MarketDataAdapter",
    "SourceConfig",
    "BinanceKlineAdapter",
    "GenericTabularAdapter",
    "AlpacaAdapter",
    "FinnhubAdapter",
    "build_market_data_adapter",
]

STANDARD_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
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


class MarketDataAdapter(Protocol):
    source_name: str

    def load(self) -> pd.DataFrame: ...


@dataclass(slots=True)
class GenericTabularAdapter:
    source_name: str
    path: Path | None = None
    uri: str | None = None
    file_format: str = "auto"
    timestamp_column: str = "timestamp"
    column_map: dict[str, str] = field(default_factory=dict)

    def _resolve_source(self) -> str:
        if self.uri:
            return self.uri
        if self.path is None:
            raise ValueError(f"{self.source_name} requires path or uri")
        return str(self.path)

    def _read(self) -> pd.DataFrame:
        source = self._resolve_source()
        suffix = Path(source).suffix.lower()
        file_format = self.file_format
        if file_format == "auto":
            if suffix in {".parquet", ".pq"}:
                file_format = "parquet"
            else:
                file_format = "csv"
        if file_format == "parquet":
            return pd.read_parquet(source)
        return pd.read_csv(source)

    def load(self) -> pd.DataFrame:
        frame = self._read().copy()
        if self.column_map:
            frame = frame.rename(columns=self.column_map)
        timestamp_column = self.timestamp_column if self.timestamp_column in frame.columns else "timestamp"
        if timestamp_column not in frame.columns:
            raise ValueError(f"{self.source_name} frame is missing a timestamp column")
        frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], utc=True, errors="coerce")
        frame = frame.rename(columns={timestamp_column: "timestamp"})
        return validate_timeseries_frame(frame, timestamp_column="timestamp")


@dataclass(slots=True)
class BinanceKlineAdapter(GenericTabularAdapter):
    def __init__(
        self,
        *,
        path: Path | None = None,
        uri: str | None = None,
        file_format: str = "auto",
    ) -> None:
        GenericTabularAdapter.__init__(
            self,
            source_name="binance",
            path=path,
            uri=uri,
            file_format=file_format,
            timestamp_column="timestamp",
            column_map={},
        )

    def load(self) -> pd.DataFrame:
        frame = self._read().copy()
        if frame.columns.tolist() == BINANCE_KLINE_COLUMNS:
            frame = frame.copy()
            frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
            frame = frame.drop(columns=["open_time", "close_time", "ignore"], errors="ignore")
            frame = frame.rename(
                columns={
                    "quote_asset_volume": "quote_volume",
                    "number_of_trades": "trade_count",
                    "taker_buy_base_asset_volume": "taker_buy_base_volume",
                    "taker_buy_quote_asset_volume": "taker_buy_quote_volume",
                }
            )
            frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
            return validate_timeseries_frame(frame, timestamp_column="timestamp")
        return super().load()

    def _read(self) -> pd.DataFrame:
        source = self._resolve_source()
        suffix = Path(source).suffix.lower()
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(source)
        return pd.read_csv(source, header=None, names=BINANCE_KLINE_COLUMNS)


@dataclass(slots=True)
class AlpacaAdapter(GenericTabularAdapter):
    def __init__(self, *, path: Path | None = None, uri: str | None = None, file_format: str = "auto", column_map: dict[str, str] | None = None) -> None:
        GenericTabularAdapter.__init__(
            self,
            source_name="alpaca",
            path=path,
            uri=uri,
            file_format=file_format,
            timestamp_column="timestamp",
            column_map=column_map or {},
        )


@dataclass(slots=True)
class FinnhubAdapter(GenericTabularAdapter):
    def __init__(self, *, path: Path | None = None, uri: str | None = None, file_format: str = "auto", column_map: dict[str, str] | None = None) -> None:
        GenericTabularAdapter.__init__(
            self,
            source_name="finnhub",
            path=path,
            uri=uri,
            file_format=file_format,
            timestamp_column="timestamp",
            column_map=column_map or {},
        )


def build_market_data_adapter(config: SourceConfig) -> MarketDataAdapter:
    kind = config.kind.lower()
    path = config.path
    uri = config.uri
    file_format = config.file_format
    if kind == "binance":
        return BinanceKlineAdapter(path=path, uri=uri, file_format=file_format)
    if kind == "alpaca":
        return AlpacaAdapter(path=path, uri=uri, file_format=file_format, column_map=dict(config.column_map))
    if kind == "finnhub":
        return FinnhubAdapter(path=path, uri=uri, file_format=file_format, column_map=dict(config.column_map))
    return GenericTabularAdapter(
        source_name=kind,
        path=path,
        uri=uri,
        file_format=file_format,
        timestamp_column=config.timestamp_column,
        column_map=dict(config.column_map),
    )
