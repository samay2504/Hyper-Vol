from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["FeatureScaler", "build_feature_frame", "fit_feature_scaler", "transform_feature_frame"]

from .volatility import build_feature_frame


@dataclass(slots=True, frozen=True)
class FeatureScaler:
    mean: np.ndarray
    scale: np.ndarray
    columns: tuple[str, ...]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        transformed = frame.copy()
        values = transformed.loc[:, self.columns].to_numpy(dtype=np.float64, copy=False)
        normalized = (values - self.mean) / self.scale
        transformed.loc[:, self.columns] = normalized
        return transformed


def fit_feature_scaler(frame: pd.DataFrame, *, columns: tuple[str, ...]) -> FeatureScaler:
    values = frame.loc[:, columns].to_numpy(dtype=np.float64, copy=False)
    mean = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0)
    safe_scale = np.where(scale == 0.0, 1.0, scale)
    return FeatureScaler(mean=mean, scale=safe_scale, columns=columns)


def transform_feature_frame(frame: pd.DataFrame, scaler: FeatureScaler) -> pd.DataFrame:
    return scaler.transform(frame)
