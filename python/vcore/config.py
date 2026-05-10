from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "SourceConfig",
    "DataConfig",
    "FeatureConfig",
    "ModelConfig",
    "TrainingConfig",
    "RiskConfig",
    "WalkForwardConfig",
    "ExportConfig",
    "PipelineConfig",
]


@dataclass(slots=True, frozen=True)
class SourceConfig:
    kind: str = "binance"
    path: Path | None = None
    uri: str | None = None
    timestamp_column: str = "timestamp"
    file_format: str = "auto"
    column_map: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class DataConfig:
    source_path: Path | None = None
    timestamp_column: str = "timestamp"
    target_column: str = "realized_vol"
    target_window: int = 21
    target_annualization: float = 252.0
    feature_columns: tuple[str, ...] = ()
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    sequence_length: int = 64
    horizon: int = 1

    def __post_init__(self) -> None:
        total = self.train_fraction + self.val_fraction + self.test_fraction
        if not 0.999 <= total <= 1.001:
            raise ValueError("data split fractions must sum to 1.0")
        if self.target_window <= 0:
            raise ValueError("target_window must be positive")
        if self.target_annualization <= 0:
            raise ValueError("target_annualization must be positive")
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")


@dataclass(slots=True, frozen=True)
class FeatureConfig:
    return_lags: tuple[int, ...] = (1, 2, 5)
    volatility_windows: tuple[int, ...] = (5, 10, 21)
    annualization: float = 252.0
    include_range_features: bool = True
    include_volume_features: bool = True


@dataclass(slots=True, frozen=True)
class ModelConfig:
    input_dim: int
    hidden_channels: int = 64
    num_levels: int = 4
    kernel_size: int = 3
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if self.num_levels <= 0:
            raise ValueError("num_levels must be positive")
        if self.kernel_size < 2:
            raise ValueError("kernel_size must be at least 2")


@dataclass(slots=True, frozen=True)
class TrainingConfig:
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 20
    patience: int = 5
    seed: int = 42
    precision: str = "16-mixed"
    num_workers: int = 2

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_epochs <= 0:
            raise ValueError("max_epochs must be positive")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")


@dataclass(slots=True, frozen=True)
class RiskConfig:
    target_vol: float = 0.10
    min_weight: float = 0.0
    max_weight: float = 2.0
    rounding_decimals: int = 4
    kelly_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.target_vol <= 0:
            raise ValueError("target_vol must be positive")
        if self.min_weight < 0:
            raise ValueError("min_weight must be non-negative")
        if self.max_weight < self.min_weight:
            raise ValueError("max_weight must be >= min_weight")
        if self.rounding_decimals < 0:
            raise ValueError("rounding_decimals must be non-negative")
        if self.kelly_fraction <= 0:
            raise ValueError("kelly_fraction must be positive")


@dataclass(slots=True, frozen=True)
class WalkForwardConfig:
    enabled: bool = False
    initial_train_fraction: float = 0.5
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    step_fraction: float = 0.15
    max_folds: int = 3
    min_train_rows: int = 128

    def __post_init__(self) -> None:
        if not 0.0 < self.initial_train_fraction < 1.0:
            raise ValueError("initial_train_fraction must be between 0 and 1")
        total = self.validation_fraction + self.test_fraction
        if not 0.0 < total < 1.0:
            raise ValueError("validation_fraction + test_fraction must be between 0 and 1")
        if not 0.0 < self.step_fraction <= 1.0:
            raise ValueError("step_fraction must be between 0 and 1")
        if self.max_folds <= 0:
            raise ValueError("max_folds must be positive")
        if self.min_train_rows <= 0:
            raise ValueError("min_train_rows must be positive")


@dataclass(slots=True, frozen=True)
class ExportConfig:
    opset_version: int = 18
    export_format_version: int = 1
    artifact_name: str = "volatility_forecaster"


@dataclass(slots=True, frozen=True)
class PipelineConfig:
    source: SourceConfig
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    training: TrainingConfig
    risk: RiskConfig
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    export: ExportConfig = ExportConfig()
