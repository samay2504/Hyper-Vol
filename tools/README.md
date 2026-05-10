**Data & Replay Tools**

- **Ingest monthly Binance files**: `tools/ingest/binance_monthly_download.py`
  - Example:

```powershell
python tools/ingest/binance_monthly_download.py --symbol BTCUSDT --year 2023 --month 01 --out-dir data/binance
```

- **Convert CSV to Parquet**: `tools/preprocess/csv_to_parquet.py`
  - Example:

```powershell
python tools/preprocess/csv_to_parquet.py --input "data/binance/BTCUSDT/202301/*.csv" --out data/parquet/BTCUSDT-202301.parquet
```

- **Replay Parquet as a stream**: `tools/mock_exchange/replay_parquet.py`
  - Modes: `stdout`, `websocket`, `kafka`
  - Example (websocket, 10x speed):

```powershell
python tools/mock_exchange/replay_parquet.py --parquet data/parquet/BTCUSDT-202301.parquet --mode websocket --host 0.0.0.0 --port 8765 --speed 10
```

- **Train from Parquet**: `tools/train/train_from_parquet.py`
  - Example:

```powershell
python tools/train/train_from_parquet.py --parquet data/parquet/BTCUSDT-202301.parquet --epochs 3 --batch-size 64
```

Dependencies/Notes:
- Python packages: `pandas`, `pyarrow`, `websockets`, `confluent-kafka` (optional), `numpy`.
- For Kafka/Redpanda: configure `--bootstrap` and `--topic` on replay script.
- For real low-latency testing: use Binance WebSocket endpoints or a local Redpanda cluster to exercise the Rust ring buffer and inference HTTP endpoints.

Recommended workflow:
1. Download monthly files with `binance_monthly_download.py`.
2. Convert to Parquet for fast loading.
3. Use `replay_parquet.py` to stream data to your Rust mock exchange or Redpanda at controllable speed.
4. Run `cargo run --bin mock_exchange` (or your Rust consumer) to verify ring buffer, inference latency, and sizing logic.

If you want, I can:
- Add a small Rust "mock exchange" that connects to the WebSocket (or Kafka) and writes into the existing `RingBuffer` in `rust/vcore_rust` for end-to-end testing.
- Add a GitHub Actions workflow that runs a small replay unit test and a short training smoke test using a small sample parquet file.
