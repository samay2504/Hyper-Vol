"""
Train the V CORE volatility model from a tabular time-series source.

The loader supports CSV and Parquet inputs. For generic datasets, provide the
column mapping and timestamp column explicitly. If realized_vol is absent, it is
derived from close-to-close log returns.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_DIR = REPO_ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from vcore.config import DataConfig, ExportConfig, FeatureConfig, ModelConfig, RiskConfig, SourceConfig, TrainingConfig, WalkForwardConfig
from vcore.data.sources import build_market_data_adapter
from vcore.export.manifest import build_manifest
from vcore.export.onnx import export_model_to_onnx
from vcore.evaluation.walk_forward import run_walk_forward_evaluation
from vcore.training.preprocessing import prepare_training_data
from vcore.training.runner import fit_from_frame


def _parse_column_map(values: list[str]) -> dict[str, str]:
    column_map: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"invalid column map entry: {item!r}; expected source=target")
        source_name, target_name = item.split("=", 1)
        source_name = source_name.strip()
        target_name = target_name.strip()
        if not source_name or not target_name:
            raise SystemExit(f"invalid column map entry: {item!r}; expected source=target")
        column_map[source_name] = target_name
    return column_map


def _build_run_id(args: argparse.Namespace) -> str:
    input_stem = args.input_path.stem.replace(" ", "_")
    source_kind = args.source_kind.replace(" ", "_")
    file_format = args.file_format.replace(" ", "_")
    return f"{input_stem}-{source_kind}-{file_format}-seed{args.seed}-e{args.epochs}-bs{args.batch_size}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and export a volatility model from a tabular market dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Dataset mapping examples:\n"
            "  --source-kind generic --input data/my_dataset.parquet --timestamp-column ts \\\n"
            "    --column-map close_px=close high_px=high low_px=low open_px=open volume_px=volume\n"
            "  --source-kind binance --file-format parquet --input data/parquet/BTCUSDT-1m-2024-02.parquet\n"
            "  --source-kind binance --file-format csv --input data/binance/BTCUSDT/202402/BTCUSDT-1m-2024-02.csv\n"
        ),
    )
    parser.add_argument("--input", "--parquet", dest="input_path", required=True, type=Path)
    parser.add_argument("--source-kind", default="generic", help="Source adapter kind for the input dataset.")
    parser.add_argument("--file-format", default="auto", choices=["auto", "csv", "parquet"], help="Force the file format when auto-detection is ambiguous.")
    parser.add_argument("--timestamp-column", default="timestamp", help="Timestamp column in the source dataset.")
    parser.add_argument("--target-column", default="realized_vol", help="Target column to predict or derive.")
    parser.add_argument("--target-window", type=int, default=30, help="Window used to derive realized volatility when the target column is missing.")
    parser.add_argument("--target-annualization", type=float, default=252.0, help="Annualization factor for the derived target series.")
    parser.add_argument("--feature-annualization", type=float, default=252.0, help="Annualization factor used by volatility feature construction.")
    parser.add_argument("--return-lags", type=int, nargs="*", default=[1, 2, 5], help="Return lag steps used for feature generation.")
    parser.add_argument("--volatility-windows", type=int, nargs="*", default=[5, 10, 21], help="Rolling windows used for volatility features.")
    parser.add_argument("--include-range-features", action=argparse.BooleanOptionalAction, default=True, help="Enable or disable high/low/open range features.")
    parser.add_argument("--include-volume-features", action=argparse.BooleanOptionalAction, default=True, help="Enable or disable volume rolling features.")
    parser.add_argument("--column-map", nargs="*", default=[], help="Repeatable source=target column mappings for generic datasets, e.g. ts=timestamp close_px=close.")
    parser.add_argument("--limit-rows", type=int, default=0, help="Optional row cap for smoke tests or fast local runs.")
    parser.add_argument("--sequence-length", type=int, default=32, help="Sequence length used to build supervised windows.")
    parser.add_argument("--epochs", type=int, default=5, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience in epochs.")
    parser.add_argument("--precision", default="32-true", help="Lightning precision setting.")
    parser.add_argument("--hidden-channels", type=int, default=8, help="TCN hidden channel width.")
    parser.add_argument("--num-levels", type=int, default=2, help="TCN stack depth.")
    parser.add_argument("--kernel-size", type=int, default=3, help="TCN kernel size.")
    parser.add_argument("--dropout", type=float, default=0.0, help="TCN dropout rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic runs.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count.")
    parser.add_argument("--walk-forward", dest="walk_forward", action="store_true", help="Enable walk-forward evaluation.")
    parser.add_argument("--no-walk-forward", dest="walk_forward", action="store_false", help="Disable walk-forward evaluation.")
    parser.add_argument("--max-folds", type=int, default=3, help="Maximum walk-forward folds.")
    parser.add_argument("--initial-train-fraction", type=float, default=0.5, help="Initial walk-forward training fraction.")
    parser.add_argument("--validation-fraction", type=float, default=0.15, help="Walk-forward validation fraction.")
    parser.add_argument("--test-fraction", type=float, default=0.15, help="Walk-forward test fraction.")
    parser.add_argument("--step-fraction", type=float, default=0.15, help="Walk-forward step fraction.")
    parser.add_argument("--min-train-rows", type=int, default=128, help="Minimum rows required for a walk-forward fold.")
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints", help="Base output directory for checkpoints, logs, reports, and exports.")
    parser.set_defaults(walk_forward=True)
    args = parser.parse_args(argv)

    source_adapter = build_market_data_adapter(
        SourceConfig(
            kind=args.source_kind,
            path=args.input_path,
            file_format=args.file_format,
            timestamp_column=args.timestamp_column,
            column_map=_parse_column_map(args.column_map),
        )
    )
    frame = source_adapter.load()
    if args.limit_rows > 0:
        frame = frame.head(args.limit_rows).copy()
    output_dir = Path(args.checkpoint_dir) / _build_run_id(args)
    feature_config = FeatureConfig(
        return_lags=tuple(args.return_lags),
        volatility_windows=tuple(args.volatility_windows),
        annualization=args.feature_annualization,
        include_range_features=args.include_range_features,
        include_volume_features=args.include_volume_features,
    )
    data_config = DataConfig(
        source_path=args.input_path,
        timestamp_column=args.timestamp_column,
        target_column=args.target_column,
        target_window=args.target_window,
        target_annualization=args.target_annualization,
        sequence_length=args.sequence_length,
    )
    prepared = prepare_training_data(frame, data_config=data_config, feature_config=feature_config)
    model_config = ModelConfig(
        input_dim=len(prepared.feature_columns),
        hidden_channels=args.hidden_channels,
        num_levels=args.num_levels,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    )
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=args.patience,
        precision=args.precision,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    walk_forward_report_path = None
    walk_forward_summary = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
            artifacts = fit_from_frame(
                frame,
                data_config=data_config,
                feature_config=feature_config,
                model_config=model_config,
                training_config=training_config,
                risk_config=RiskConfig(),
                checkpoint_dir=output_dir / "train",
            )
            if args.walk_forward:
                walk_forward_config = WalkForwardConfig(
                    enabled=True,
                    initial_train_fraction=args.initial_train_fraction,
                    validation_fraction=args.validation_fraction,
                    test_fraction=args.test_fraction,
                    step_fraction=args.step_fraction,
                    max_folds=args.max_folds,
                    min_train_rows=args.min_train_rows,
                )
                walk_forward_report = run_walk_forward_evaluation(
                    frame,
                    data_config=data_config,
                    feature_config=feature_config,
                    model_config=model_config,
                    training_config=training_config,
                    risk_config=RiskConfig(),
                    walk_forward_config=walk_forward_config,
                    checkpoint_dir=output_dir / "walk_forward",
                )
                walk_forward_report_path = output_dir / "walk_forward_report.json"
                walk_forward_report.save_json(walk_forward_report_path)
                walk_forward_summary = walk_forward_report.summary
            sample = torch.zeros((1, data_config.sequence_length, model_config.input_dim), dtype=torch.float32)
            manifest = build_manifest(
                model_name="volatility_tcn",
                version="0.1.0",
                data_source=args.input_path.as_posix(),
                feature_names=artifacts.feature_columns,
                hyperparameters={
                    "data": asdict(data_config),
                    "features": asdict(feature_config),
                    "model": asdict(model_config),
                    "training": asdict(training_config),
                    "risk": asdict(RiskConfig()),
                },
                target_definition=data_config.target_column,
                export_config=ExportConfig(),
            )
            onnx_path = output_dir / "volatility_tcn.onnx"
            export_model_to_onnx(artifacts.model.model, sample, output_path=onnx_path, manifest=manifest)
    summary = {
        "training_complete": True,
        "epochs": args.epochs,
        "feature_count": len(artifacts.feature_columns),
        "train_loss": artifacts.train_loss,
        "val_loss": artifacts.validation_loss,
        "best_checkpoint_path": str(artifacts.best_checkpoint_path) if artifacts.best_checkpoint_path is not None else None,
        "checkpoint_dir": str(output_dir),
        "onnx_path": str(output_dir / "volatility_tcn.onnx"),
        "manifest_path": str((output_dir / "volatility_tcn.onnx").with_suffix(".json")),
        "walk_forward_enabled": bool(args.walk_forward),
        "walk_forward_report_path": str(walk_forward_report_path) if walk_forward_report_path is not None else None,
        "walk_forward_summary": walk_forward_summary,
        "run_id": _build_run_id(args),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
