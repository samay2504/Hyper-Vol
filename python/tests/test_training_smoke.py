from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from vcore.config import DataConfig, FeatureConfig, ModelConfig, RiskConfig, TrainingConfig
from vcore.training.runner import fit_from_frame


def test_training_smoke_runs_end_to_end(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    data_config = DataConfig(sequence_length=8, train_fraction=0.7, val_fraction=0.15, test_fraction=0.15)
    feature_config = FeatureConfig()
    model_config = ModelConfig(input_dim=15, hidden_channels=8, num_levels=2, kernel_size=3, dropout=0.0)
    training_config = TrainingConfig(batch_size=16, max_epochs=1, patience=0, precision="32-true")
    risk_config = RiskConfig()
    artifacts = fit_from_frame(
        sample_frame,
        data_config=data_config,
        feature_config=feature_config,
        model_config=model_config,
        training_config=training_config,
        risk_config=risk_config,
        checkpoint_dir=tmp_path,
    )
    assert artifacts.feature_columns
    assert artifacts.model.model is not None
