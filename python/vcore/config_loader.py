from __future__ import annotations

from pathlib import Path
import tomllib

from vcore.config import (
    DataConfig,
    FeatureConfig,
    ModelConfig,
    PipelineConfig,
    RiskConfig,
    SourceConfig,
    TrainingConfig,
    WalkForwardConfig,
)

__all__ = ["load_pipeline_config"]


def _section(mapping: dict[str, object], name: str) -> dict[str, object]:
    value = mapping.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"[{name}] must be a TOML table")
    return value


def load_pipeline_config(path: Path | str) -> PipelineConfig:
    with Path(path).open("rb") as handle:
        raw = tomllib.load(handle)
    source_data = _section(raw, "source")
    if "path" in source_data and source_data["path"] is not None:
        source_data["path"] = Path(source_data["path"])
    source = SourceConfig(**source_data)
    data_data = _section(raw, "data")
    if "source_path" in data_data and data_data["source_path"] is not None:
        data_data["source_path"] = Path(data_data["source_path"])
    elif source.path is not None:
        data_data["source_path"] = source.path
    data = DataConfig(**data_data)
    features = FeatureConfig(**_section(raw, "features"))
    model = ModelConfig(**_section(raw, "model"))
    training = TrainingConfig(**_section(raw, "training"))
    risk = RiskConfig(**_section(raw, "risk"))
    walk_forward = WalkForwardConfig(**_section(raw, "walk_forward")) if "walk_forward" in raw else WalkForwardConfig()
    return PipelineConfig(
        source=source,
        data=data,
        features=features,
        model=model,
        training=training,
        risk=risk,
        walk_forward=walk_forward,
    )
