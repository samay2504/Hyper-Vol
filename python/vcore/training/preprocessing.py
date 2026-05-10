from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vcore.config import DataConfig, FeatureConfig
from vcore.data.io import temporal_split, validate_timeseries_frame
from vcore.features.prepare import FeatureScaler, build_feature_frame, fit_feature_scaler, transform_feature_frame
from vcore.features.volatility import log_returns, rolling_realized_volatility

__all__ = ["PreparedTrainingData", "prepare_training_data"]


@dataclass(slots=True, frozen=True)
class PreparedTrainingData:
    validated: pd.DataFrame
    feature_columns: tuple[str, ...]
    scaler: FeatureScaler
    normalized: pd.DataFrame


def prepare_training_data(
    frame: pd.DataFrame,
    *,
    data_config: DataConfig,
    feature_config: FeatureConfig,
) -> PreparedTrainingData:
    validated = validate_timeseries_frame(frame, timestamp_column=data_config.timestamp_column)
    if data_config.target_column not in validated.columns:
        derived_target = rolling_realized_volatility(
            log_returns(validated["close"].to_numpy(dtype=np.float64, copy=False)),
            window=data_config.target_window,
            annualization=data_config.target_annualization,
        )
        validated = validated.copy()
        validated[data_config.target_column] = derived_target
    split = temporal_split(
        validated,
        train_fraction=data_config.train_fraction,
        validation_fraction=data_config.val_fraction,
        test_fraction=data_config.test_fraction,
    )
    train_features = build_feature_frame(
        split.train,
        price_column="close",
        high_column="high",
        low_column="low",
        open_column="open",
        volume_column="volume",
        return_lags=feature_config.return_lags,
        volatility_windows=feature_config.volatility_windows,
        annualization=feature_config.annualization,
        include_range_features=feature_config.include_range_features,
        include_volume_features=feature_config.include_volume_features,
    )
    feature_columns = tuple(column for column in train_features.columns if column != data_config.target_column)
    train_features = train_features.copy()
    train_features[data_config.target_column] = split.train[data_config.target_column].to_numpy(dtype=np.float64, copy=False)

    full_features = build_feature_frame(
        validated,
        price_column="close",
        high_column="high",
        low_column="low",
        open_column="open",
        volume_column="volume",
        return_lags=feature_config.return_lags,
        volatility_windows=feature_config.volatility_windows,
        annualization=feature_config.annualization,
        include_range_features=feature_config.include_range_features,
        include_volume_features=feature_config.include_volume_features,
    )
    full_features = full_features.copy()
    full_features[data_config.target_column] = validated[data_config.target_column].to_numpy(dtype=np.float64, copy=False)

    scaler = fit_feature_scaler(train_features.drop(columns=[data_config.target_column]), columns=feature_columns)
    normalized = transform_feature_frame(full_features.drop(columns=[data_config.target_column]), scaler)
    normalized[data_config.target_column] = validated[data_config.target_column].to_numpy(dtype=np.float64, copy=False)
    normalized = normalized.dropna(axis=0).reset_index(drop=True)
    return PreparedTrainingData(
        validated=validated,
        feature_columns=feature_columns,
        scaler=scaler,
        normalized=normalized,
    )
