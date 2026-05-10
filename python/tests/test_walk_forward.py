from __future__ import annotations

from pathlib import Path

import pandas as pd

from vcore.config import DataConfig, FeatureConfig, ModelConfig, RiskConfig, TrainingConfig, WalkForwardConfig
from vcore.evaluation.walk_forward import run_walk_forward_evaluation


def test_walk_forward_evaluation_produces_report(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    report = run_walk_forward_evaluation(
        sample_frame,
        data_config=DataConfig(sequence_length=8, train_fraction=0.7, val_fraction=0.15, test_fraction=0.15),
        feature_config=FeatureConfig(),
        model_config=ModelConfig(input_dim=15, hidden_channels=8, num_levels=2, kernel_size=3, dropout=0.0),
        training_config=TrainingConfig(batch_size=16, max_epochs=1, patience=0, precision="32-true"),
        risk_config=RiskConfig(),
        walk_forward_config=WalkForwardConfig(enabled=True, initial_train_fraction=0.5, validation_fraction=0.15, test_fraction=0.15, step_fraction=0.15, max_folds=1, min_train_rows=32),
        checkpoint_dir=tmp_path,
    )
    assert report.folds
    assert report.summary["folds"] == 1.0
    assert report.summary["mean_model_rmse"] >= 0.0
