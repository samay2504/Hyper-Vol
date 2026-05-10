from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from vcore.config import DataConfig, FeatureConfig, ModelConfig, RiskConfig, TrainingConfig
from vcore.data.windows import build_sequence_windows
from vcore.models.tcn import VolatilityTCN
from vcore.training.dataset import SequenceDataset
from vcore.training.module import VolatilityLightningModule
from vcore.training.preprocessing import PreparedTrainingData, prepare_training_data
from vcore.utils.seed import seed_everything

__all__ = ["TrainingArtifacts", "build_lightning_trainer", "fit_from_frame"]


@dataclass(slots=True, frozen=True)
class TrainingArtifacts:
    model: VolatilityLightningModule
    trainer: pl.Trainer
    scaler: object
    feature_columns: tuple[str, ...]
    train_loss: float | None = None
    validation_loss: float | None = None
    best_checkpoint_path: Path | None = None
    log_dir: Path | None = None


def build_lightning_trainer(config: TrainingConfig, *, checkpoint_dir: Path) -> pl.Trainer:
    for logger_name in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    precision = config.precision if torch.cuda.is_available() else "32-true"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=config.patience, mode="min"),
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="volatility-{epoch:02d}-{val_loss:.6f}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        ),
    ]
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    # Ensure max_epochs is a plain int (protect against TOML parsing or unexpected types)
    max_epochs = int(config.max_epochs)
    return pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=max_epochs,
        precision=precision,
        callbacks=callbacks,
        logger=False,
        log_every_n_steps=50,
        enable_progress_bar=True,
        enable_checkpointing=True,
        enable_model_summary=False,
        deterministic=True,
    )


def fit_from_frame(
    frame: pd.DataFrame,
    *,
    data_config: DataConfig,
    feature_config: FeatureConfig,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    risk_config: RiskConfig,
    checkpoint_dir: Path,
) -> TrainingArtifacts:
    del risk_config
    seed_everything(training_config.seed)
    prepared_data: PreparedTrainingData = prepare_training_data(frame, data_config=data_config, feature_config=feature_config)
    normalized = prepared_data.normalized
    feature_columns = prepared_data.feature_columns
    if model_config.input_dim != len(feature_columns):
        raise ValueError(
            f"model input_dim={model_config.input_dim} does not match feature count={len(feature_columns)}"
        )
    target = normalized[data_config.target_column].to_numpy(dtype=np.float64, copy=False)
    features = normalized.loc[:, feature_columns].to_numpy(dtype=np.float64, copy=False)
    windows = build_sequence_windows(
        features,
        target,
        sequence_length=data_config.sequence_length,
        horizon=data_config.horizon,
    )
    window_features, window_targets, _ = windows
    split_point = int(len(window_targets) * data_config.train_fraction)
    validation_point = split_point + int(len(window_targets) * data_config.val_fraction)
    train_dataset = SequenceDataset(window_features[:split_point], window_targets[:split_point])
    validation_dataset = SequenceDataset(window_features[split_point:validation_point], window_targets[split_point:validation_point])
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
        persistent_workers=training_config.num_workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
        persistent_workers=training_config.num_workers > 0,
    )
    model = VolatilityTCN(**asdict(model_config))
    lightning_module = VolatilityLightningModule(
        model,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    trainer = build_lightning_trainer(training_config, checkpoint_dir=checkpoint_dir)
    trainer.fit(lightning_module, train_loader, validation_loader)
    checkpoint_callback = next((callback for callback in trainer.callbacks if isinstance(callback, ModelCheckpoint)), None)
    train_loss = trainer.callback_metrics.get("train_loss")
    validation_loss = trainer.callback_metrics.get("val_loss")
    return TrainingArtifacts(
        model=lightning_module,
        trainer=trainer,
        scaler=prepared_data.scaler,
        feature_columns=feature_columns,
        train_loss=float(train_loss.item()) if train_loss is not None else None,
        validation_loss=float(validation_loss.item()) if validation_loss is not None else None,
        best_checkpoint_path=Path(checkpoint_callback.best_model_path) if checkpoint_callback and checkpoint_callback.best_model_path else None,
        log_dir=None,
    )
