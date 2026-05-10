from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from dataclasses import asdict

from vcore.config import DataConfig, ExportConfig, FeatureConfig, ModelConfig, RiskConfig, SourceConfig, TrainingConfig, WalkForwardConfig
from vcore.config_loader import load_pipeline_config
from vcore.data.sources import build_market_data_adapter
from vcore.export.manifest import build_manifest
from vcore.export.onnx import export_model_to_onnx
from vcore.evaluation.walk_forward import run_walk_forward_evaluation
from vcore.training.runner import fit_from_frame

__all__ = ["main"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the V CORE volatility forecaster")
    parser.add_argument("--config", type=Path, help="TOML config that declares the data source and training settings")
    parser.add_argument("--data", type=Path, help="Legacy direct data path for a single-file run")
    parser.add_argument("--output-dir", type=Path, help="Directory for checkpoints, reports, and ONNX export")
    parser.add_argument("--report-path", type=Path, help="Explicit walk-forward report path")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.config is not None:
        pipeline = load_pipeline_config(args.config)
        source_config = pipeline.source
        data_config = pipeline.data
        feature_config = pipeline.features
        model_config = pipeline.model
        training_config = pipeline.training
        risk_config = pipeline.risk
        walk_forward_config = pipeline.walk_forward
        output_dir = args.output_dir or Path("artifacts")
    else:
        if args.data is None or args.output_dir is None:
            raise SystemExit("either --config or both --data and --output-dir are required")
        source_config = SourceConfig(kind="generic", path=args.data)
        data_config = DataConfig(source_path=args.data)
        feature_config = FeatureConfig()
        model_config = ModelConfig(input_dim=15)
        training_config = TrainingConfig()
        risk_config = RiskConfig()
        walk_forward_config = WalkForwardConfig(enabled=False)
        output_dir = args.output_dir

    adapter = build_market_data_adapter(source_config)
    frame = adapter.load()
    output_dir.mkdir(parents=True, exist_ok=True)

    if walk_forward_config.enabled:
        report = run_walk_forward_evaluation(
            frame,
            data_config=data_config,
            feature_config=feature_config,
            model_config=model_config,
            training_config=training_config,
            risk_config=risk_config,
            walk_forward_config=walk_forward_config,
            checkpoint_dir=output_dir / "walk_forward",
        )
        report_path = args.report_path or (output_dir / "walk_forward_report.json")
        report.save_json(report_path)

    artifacts = fit_from_frame(
        frame,
        data_config=data_config,
        feature_config=feature_config,
        model_config=model_config,
        training_config=training_config,
        risk_config=risk_config,
        checkpoint_dir=output_dir,
    )
    sample = torch.zeros((1, data_config.sequence_length, model_config.input_dim), dtype=torch.float32)
    manifest = build_manifest(
        model_name="volatility_tcn",
        version="0.1.0",
        data_source=str(args.config or args.data or source_config.path or source_config.uri),
        feature_names=artifacts.feature_columns,
        hyperparameters={
            "source": asdict(source_config),
            "data": asdict(data_config),
            "features": asdict(feature_config),
            "model": asdict(model_config),
            "training": asdict(training_config),
            "risk": asdict(risk_config),
        },
        target_definition=data_config.target_column,
        export_config=ExportConfig(),
    )
    export_model_to_onnx(
        artifacts.model.model,
        sample,
        output_path=output_dir / "volatility_tcn.onnx",
        manifest=manifest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
