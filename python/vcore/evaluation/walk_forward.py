from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from vcore.backtest.engine import BacktestConfig, run_volatility_target_backtest
from vcore.config import DataConfig, FeatureConfig, ModelConfig, RiskConfig, TrainingConfig, WalkForwardConfig
from vcore.metrics.regression import mae, mape, rmse
from vcore.models.tcn import VolatilityTCN
from vcore.training.dataset import SequenceDataset
from vcore.training.preprocessing import prepare_training_data
from vcore.training.runner import build_lightning_trainer
from vcore.training.module import VolatilityLightningModule
from vcore.data.windows import build_sequence_windows

__all__ = ["FoldResult", "WalkForwardReport", "run_walk_forward_evaluation"]


@dataclass(slots=True)
class FoldResult:
    fold_index: int
    train_rows: int
    validation_rows: int
    test_rows: int
    model_rmse: float
    model_mae: float
    model_mape: float
    baseline_rmse: float
    baseline_mae: float
    baseline_mape: float
    strategy_annualized_vol: float
    baseline_annualized_vol: float
    strategy_max_drawdown: float
    baseline_max_drawdown: float
    turnover: float


@dataclass(slots=True)
class WalkForwardReport:
    folds: list[FoldResult]
    summary: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "folds": [asdict(fold) for fold in self.folds],
            "summary": dict(self.summary),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass(slots=True, frozen=True)
class _FoldSlice:
    train_stop: int
    validation_stop: int
    test_stop: int


def _build_fold_slices(row_count: int, config: WalkForwardConfig) -> list[_FoldSlice]:
    if row_count < 4:
        raise ValueError("walk-forward evaluation requires at least four rows")
    train_size = max(int(row_count * config.initial_train_fraction), config.min_train_rows)
    validation_size = max(int(row_count * config.validation_fraction), 1)
    test_size = max(int(row_count * config.test_fraction), 1)
    step_size = max(int(row_count * config.step_fraction), test_size)
    slices: list[_FoldSlice] = []
    train_stop = train_size
    while len(slices) < config.max_folds:
        validation_stop = train_stop + validation_size
        test_stop = validation_stop + test_size
        if test_stop > row_count:
            break
        slices.append(_FoldSlice(train_stop=train_stop, validation_stop=validation_stop, test_stop=test_stop))
        train_stop += step_size
    if not slices:
        raise ValueError("no walk-forward folds could be built from the provided frame")
    return slices


def _predict(model: VolatilityTCN, feature_windows: np.ndarray, batch_size: int) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(feature_windows), batch_size):
            batch = torch.from_numpy(feature_windows[start : start + batch_size]).to(device=device, dtype=torch.float32)
            outputs = model(batch).detach().cpu().numpy().reshape(-1)
            predictions.append(outputs)
    return np.concatenate(predictions) if predictions else np.empty((0,), dtype=np.float64)


def _naive_baseline(targets: np.ndarray, target_indices: np.ndarray) -> np.ndarray:
    baseline = np.empty((len(target_indices),), dtype=np.float64)
    for index, target_index in enumerate(target_indices):
        previous = target_index - 1
        baseline[index] = targets[previous] if previous >= 0 else targets[target_index]
    return baseline


def run_walk_forward_evaluation(
    frame: pd.DataFrame,
    *,
    data_config: DataConfig,
    feature_config: FeatureConfig,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    risk_config: RiskConfig,
    walk_forward_config: WalkForwardConfig,
    checkpoint_dir: Path,
) -> WalkForwardReport:
    validated = prepare_training_data(frame, data_config=data_config, feature_config=feature_config).validated
    fold_slices = _build_fold_slices(len(validated), walk_forward_config)
    folds: list[FoldResult] = []
    for fold_index, fold_slice in enumerate(fold_slices, start=1):
        fold_frame = validated.iloc[: fold_slice.test_stop].reset_index(drop=True)
        prepared = prepare_training_data(fold_frame, data_config=data_config, feature_config=feature_config)
        normalized = prepared.normalized
        target = normalized[data_config.target_column].to_numpy(dtype=np.float64, copy=False)
        features = normalized.loc[:, prepared.feature_columns].to_numpy(dtype=np.float64, copy=False)
        windows = build_sequence_windows(
            features,
            target,
            sequence_length=data_config.sequence_length,
            horizon=data_config.horizon,
        )
        feature_windows, target_values, target_indices = windows
        train_end = max(int(len(feature_windows) * data_config.train_fraction), 1)
        validation_end = max(train_end + int(len(feature_windows) * data_config.val_fraction), train_end + 1)
        validation_end = min(validation_end, len(feature_windows) - 1) if len(feature_windows) > 1 else train_end
        if validation_end <= train_end:
            continue
        train_dataset = SequenceDataset(feature_windows[:train_end], target_values[:train_end])
        validation_dataset = SequenceDataset(feature_windows[train_end:validation_end], target_values[train_end:validation_end])
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=training_config.batch_size, shuffle=False, num_workers=0)
        validation_loader = torch.utils.data.DataLoader(validation_dataset, batch_size=training_config.batch_size, shuffle=False, num_workers=0)

        model = VolatilityTCN(**asdict(model_config))
        lightning_module = VolatilityLightningModule(
            model,
            learning_rate=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        trainer = build_lightning_trainer(training_config, checkpoint_dir=checkpoint_dir / f"fold_{fold_index:02d}")
        trainer.fit(lightning_module, train_loader, validation_loader)

        test_start = validation_end
        test_features = feature_windows[test_start:]
        test_targets = target_values[test_start:].astype(np.float64, copy=False)
        test_indices = target_indices[test_start:]
        test_count = min(len(test_features), len(test_targets), len(test_indices))
        if test_count == 0:
            continue
        test_features = test_features[:test_count]
        test_targets = test_targets[:test_count]
        test_indices = test_indices[:test_count]
        model_predictions = _predict(lightning_module.model, test_features, batch_size=training_config.batch_size)
        baseline_predictions = _naive_baseline(target, test_indices)
        returns = validated["close"].pct_change().fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        aligned_returns = returns[test_indices]
        backtest = run_volatility_target_backtest(
            aligned_returns,
            model_predictions,
            config=BacktestConfig(
                target_vol=risk_config.target_vol,
                min_weight=risk_config.min_weight,
                max_weight=risk_config.max_weight,
                transaction_cost_bps=1.0,
                slippage_bps=0.0,
                rounding_decimals=risk_config.rounding_decimals,
                kelly_fraction=risk_config.kelly_fraction,
            ),
        )
        folds.append(
            FoldResult(
                fold_index=fold_index,
                train_rows=len(train_dataset),
                validation_rows=len(validation_dataset),
                test_rows=len(test_features),
                model_rmse=rmse(test_targets, model_predictions),
                model_mae=mae(test_targets, model_predictions),
                model_mape=mape(test_targets, np.maximum(model_predictions, 1e-12)),
                baseline_rmse=rmse(test_targets, baseline_predictions),
                baseline_mae=mae(test_targets, baseline_predictions),
                baseline_mape=mape(test_targets, np.maximum(baseline_predictions, 1e-12)),
                strategy_annualized_vol=backtest.annualized_vol,
                baseline_annualized_vol=backtest.baseline_annualized_vol,
                strategy_max_drawdown=backtest.max_drawdown,
                baseline_max_drawdown=backtest.baseline_max_drawdown,
                turnover=backtest.turnover,
            )
        )
    if not folds:
        raise ValueError("walk-forward evaluation produced no folds")

    summary = {
        "folds": float(len(folds)),
        "mean_model_rmse": float(np.mean([fold.model_rmse for fold in folds])),
        "mean_baseline_rmse": float(np.mean([fold.baseline_rmse for fold in folds])),
        "mean_model_mae": float(np.mean([fold.model_mae for fold in folds])),
        "mean_baseline_mae": float(np.mean([fold.baseline_mae for fold in folds])),
        "mean_strategy_annualized_vol": float(np.mean([fold.strategy_annualized_vol for fold in folds])),
        "mean_baseline_annualized_vol": float(np.mean([fold.baseline_annualized_vol for fold in folds])),
    }
    return WalkForwardReport(folds=folds, summary=summary)
