from __future__ import annotations

import pandas as pd

from vcore.data.io import temporal_split, validate_timeseries_frame


def test_validate_timeseries_frame_sorts_and_normalizes(sample_frame: pd.DataFrame) -> None:
    validated = validate_timeseries_frame(sample_frame, timestamp_column="timestamp")
    assert validated["timestamp"].is_monotonic_increasing
    assert str(validated["timestamp"].dtype).startswith("datetime64[ns, UTC]")


def test_temporal_split_is_order_preserving(sample_frame: pd.DataFrame) -> None:
    validated = validate_timeseries_frame(sample_frame, timestamp_column="timestamp")
    split = temporal_split(validated, train_fraction=0.7, validation_fraction=0.15, test_fraction=0.15)
    assert len(split.train) > 0
    assert len(split.validation) > 0
    assert len(split.test) > 0
    assert split.train["timestamp"].max() < split.validation["timestamp"].min()
    assert split.validation["timestamp"].max() < split.test["timestamp"].min()
