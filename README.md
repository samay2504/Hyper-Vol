# V CORE / HYPER VOL

V CORE is a volatility forecasting and volatility targeting monorepo. Python owns data ingestion, feature construction, model training, walk-forward evaluation, and export. Rust owns deterministic sizing, artifact loading, and the low-latency service boundary.

## Repository Map

- `python/` research code, feature engineering, Lightning training, backtesting, ONNX export, and tests
- `tools/` ingest, preprocess, and train entrypoints used by the full pipeline
- `rust/` deterministic sizing, ring buffers, and inference support types
- `service/` Rust HTTP service that loads exported model artifacts
- `artifacts/` generated checkpoints, ONNX files, manifests, and evaluation reports
- `data/` raw Binance and processed parquet datasets

## What This Pipeline Does

1. Loads a tabular market dataset from CSV or Parquet.
2. Maps columns into the expected market-data schema.
3. Derives or consumes the volatility target.
4. Builds features and sequence windows.
5. Trains the TCN model.
6. Optionally runs walk-forward evaluation on the same dataset.
7. Exports an ONNX model and JSON manifest for Rust.
8. Verifies the exported artifacts in the Rust service.

## Reproducible Setup

Use the same Python version and package set on Windows, macOS, and Linux. The project targets Python 3.11+ and Rust stable.

Python setup:

```bash
cd python
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

On macOS or Linux, replace the activation command with:

```bash
source .venv/bin/activate
```

Rust setup:

```bash
cargo test
```

## Data Expectations

The training entrypoint is now dataset-flexible and does not require a bespoke script per dataset. It supports:

- CSV or Parquet input
- Custom timestamp columns
- Column remapping for generic datasets
- Binance kline inputs with the native Binance layout
- Optional range features and volume features that auto-skip when the required columns are absent

The minimum useful schema is a time column plus close prices. If `realized_vol` is missing, the pipeline derives it from close-to-close log returns.

### Column Mapping

Use `--column-map` to map source names into the canonical schema:

- `ts=timestamp`
- `close_px=close`
- `open_px=open`
- `high_px=high`
- `low_px=low`
- `volume_px=volume`

If your dataset already uses the canonical names, you do not need a mapping.

## End-to-End Runbook

### 1. Ingest Binance monthly data

```powershell
python tools/ingest/binance_monthly_download.py --symbol BTCUSDT --year 2024 --month 02 --out-dir data/binance
```

### 2. Convert raw CSV to parquet training data

For Binance kline CSVs:

```powershell
python tools/preprocess/csv_to_parquet.py --input data/binance/BTCUSDT/202402/BTCUSDT-1m-2024-02.csv --out data/parquet/BTCUSDT-1m-2024-02.parquet --schema binance-kline --target-window 30
```

For a generic tabular dataset, use the same script with `--schema auto` or preprocess externally, then point the trainer at the resulting CSV or parquet file.

### 3. Train, evaluate, and export artifacts

The primary entrypoint is `tools/train/train_from_parquet.py`. It emits machine-readable JSON only, runs walk-forward evaluation by default, and exports both ONNX and manifest files.

```powershell
python tools/train/train_from_parquet.py --input data/parquet/BTCUSDT-1m-2024-02.parquet --source-kind generic --file-format parquet --checkpoint-dir artifacts/checkpoints
```

Useful flags:

- `--no-walk-forward` to skip walk-forward evaluation for a quick smoke run
- `--walk-forward` to force evaluation explicitly
- `--column-map` to align arbitrary source columns with the canonical schema
- `--timestamp-column` to point at a non-default time column
- `--include-range-features` and `--include-volume-features` to adapt to sparse datasets
- `--num-workers` to control dataloader concurrency
- `--epochs`, `--batch-size`, `--precision`, `--seed` to control reproducibility

### 4. Inspect the output

Each run writes into a deterministic subdirectory under the chosen checkpoint root. The run output includes:

- a training checkpoint under `train/`
- a walk-forward report when enabled
- `volatility_tcn.onnx`
- `volatility_tcn.json`
- a JSON summary printed to stdout

Example layout:

```text
artifacts/checkpoints/<run-id>/
	train/
		volatility-epoch=..-val_loss=..ckpt
	walk_forward/
		fold_01/
		fold_02/
	walk_forward_report.json
	volatility_tcn.onnx
	volatility_tcn.json
```

### 5. Load the artifact in Rust

```powershell
cargo run --manifest-path service/Cargo.toml -- --manifest artifacts/checkpoints/<run-id>/volatility_tcn.json --onnx artifacts/checkpoints/<run-id>/volatility_tcn.onnx
```

Then query the service:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/artifact | ConvertTo-Json -Depth 5
```

## Walk-Forward Evaluation

Walk-forward evaluation is part of the standard pipeline. It uses the same dataset and configuration to produce fold-level metrics and a summary report. This is the right path when you want an honest estimate of how the model behaves as the training window advances through time.

Recommended starting point:

- use `--walk-forward`
- keep `--max-folds` small for smoke tests
- increase `--max-folds` only after the export path is stable

The JSON summary includes the walk-forward aggregate metrics so the run can be consumed by automation without parsing console logs.

## Rust Integration

The Rust service expects the exported manifest and ONNX model pair. The manifest must contain the model metadata, feature list, target definition, and hyperparameters. The service validates both files before exposing the artifact endpoint.

Relevant Rust entrypoints:

- `service/src/main.rs` for the HTTP service
- `rust/vcore_rust/src/infer.rs` for manifest and ONNX artifact loading

## Reproducibility Notes

- Use the same dataset version, seed, and feature flags when comparing results.
- Keep `--source-kind`, `--file-format`, and `--column-map` explicit for non-Binance data.
- Prefer the JSON summary emitted by the training script as the authoritative run record.
- The pipeline is deterministic by default where the underlying libraries allow it.
- For repeated experiments, keep the checkpoint root stable and let the run ID encode the configuration.

## Troubleshooting

- If the trainer reports a missing timestamp column, set `--timestamp-column` and/or `--column-map`.
- If the model input dimension mismatches the feature count, check your feature flags and source columns.
- If Rust cannot load the artifact, verify that the manifest and ONNX file come from the same run.
- If walk-forward produces no folds, increase the dataset size or relax the fold configuration.

## Design Note

TCNs are used because they preserve causality, train stably on long windows, and run efficiently at inference time. Python owns research, feature generation, and model export; Rust owns deterministic sizing, validation, and the low-latency execution boundary. Zero copy is used only when input tensors are already contiguous and owned by the caller; the boundary copies whenever that keeps ownership, alignment, or validation simpler. Look-ahead bias is avoided by constructing windows from past observations only and by lagging forecasts before sizing. Deterministic sizing is enforced in Rust with explicit clamps, rounding rules, and invalid-output guards.
