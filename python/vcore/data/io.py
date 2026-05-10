from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

__all__ = ["TimeSplit", "load_timeseries", "temporal_split", "validate_timeseries_frame"]


@dataclass(slots=True, frozen=True)
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_timeseries(path: Path | str, *, timestamp_column: str) -> pd.DataFrame:
    source_path = Path(path)
    if source_path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(source_path)
    else:
        frame = pd.read_csv(source_path)
    return validate_timeseries_frame(frame, timestamp_column=timestamp_column)


def validate_timeseries_frame(frame: pd.DataFrame, *, timestamp_column: str) -> pd.DataFrame:
    if timestamp_column not in frame.columns:
        raise ValueError(f"missing timestamp column: {timestamp_column}")
    validated = frame.copy()
    validated[timestamp_column] = pd.to_datetime(validated[timestamp_column], utc=True)
    validated = validated.sort_values(timestamp_column, kind="mergesort").reset_index(drop=True)
    if validated[timestamp_column].isna().any():
        raise ValueError("timestamp column contains invalid values")
    if validated.duplicated(subset=[timestamp_column]).any():
        raise ValueError("timestamp column contains duplicates")
    return validated


def temporal_split(
    frame: pd.DataFrame,
    *,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> TimeSplit:
    total = train_fraction + validation_fraction + test_fraction
    if not 0.999 <= total <= 1.001:
        raise ValueError("split fractions must sum to 1.0")
    if len(frame) < 3:
        raise ValueError("frame must contain at least three rows")
    train_end = int(len(frame) * train_fraction)
    validation_end = train_end + int(len(frame) * validation_fraction)
    train = frame.iloc[:train_end].reset_index(drop=True)
    validation = frame.iloc[train_end:validation_end].reset_index(drop=True)
    test = frame.iloc[validation_end:].reset_index(drop=True)
    if train.empty or validation.empty or test.empty:
        raise ValueError("all splits must contain at least one row")
    return TimeSplit(train=train, validation=validation, test=test)
