"""
Replay a Parquet file as a live tick stream.
Modes:
 - stdout: print JSON lines
 - websocket: run a websocket server and broadcast messages to connected clients
 - kafka: publish to a Kafka topic (requires confluent_kafka)

Usage:
  python tools/mock_exchange/replay_parquet.py --parquet data/parquet/BTCUSDT-202301.parquet --mode websocket --host 0.0.0.0 --port 8765 --speed 10

Speed: multiplier >1 means faster-than-real-time (e.g., 10x).
"""
from __future__ import annotations
import argparse
import asyncio
import json
import time
from typing import Any
import pandas as pd
import numpy as np


def row_to_message(row: pd.Series) -> dict[str, Any]:
    # Minimal normalized message
    return {
        'timestamp': int(pd.Timestamp(row['timestamp']).timestamp() * 1000) if 'timestamp' in row else None,
        'price': float(row.get('price') or row.get('close') or row.get('last') or np.nan),
        'size': float(row.get('qty') or row.get('volume') or 0),
        'raw': row.to_dict(),
    }


async def stdout_replay(df: pd.DataFrame, speed: float):
    last_ts = None
    for _, row in df.iterrows():
        msg = row_to_message(row)
        now_ts = msg['timestamp'] or int(time.time() * 1000)
        if last_ts is not None:
            delta = (now_ts - last_ts) / 1000.0 / speed
            await asyncio.sleep(max(0, delta))
        print(json.dumps(msg))
        last_ts = now_ts


async def websocket_server(df: pd.DataFrame, host: str, port: int, speed: float):
    import websockets

    clients = set()

    async def handler(ws, path):
        clients.add(ws)
        try:
            await ws.wait_closed()
        finally:
            clients.remove(ws)

    server = await websockets.serve(handler, host, port)
    print(f"WebSocket server on ws://{host}:{port}")
    last_ts = None
    try:
        for _, row in df.iterrows():
            msg = row_to_message(row)
            now_ts = msg['timestamp'] or int(time.time() * 1000)
            if last_ts is not None:
                delta = (now_ts - last_ts) / 1000.0 / speed
                await asyncio.sleep(max(0, delta))
            payload = json.dumps(msg)
            if clients:
                await asyncio.wait([c.send(payload) for c in list(clients)])
            last_ts = now_ts
    finally:
        server.close()
        await server.wait_closed()


async def kafka_replay(df: pd.DataFrame, bootstrap: str, topic: str, speed: float):
    try:
        from confluent_kafka import Producer
    except Exception as e:
        raise SystemExit('confluent_kafka required for kafka mode: pip install confluent-kafka')
    p = Producer({'bootstrap.servers': bootstrap})

    def delivery(err, msg):
        if err:
            print('Delivery failed:', err)

    last_ts = None
    for _, row in df.iterrows():
        msg = row_to_message(row)
        now_ts = msg['timestamp'] or int(time.time() * 1000)
        if last_ts is not None:
            delta = (now_ts - last_ts) / 1000.0 / speed
            time.sleep(max(0, delta))
        p.produce(topic, json.dumps(msg).encode('utf8'), callback=delivery)
        p.poll(0)
        last_ts = now_ts
    p.flush()


def load_parquet(path: str) -> pd.DataFrame:
    print(f"Loading {path}")
    df = pd.read_parquet(path)
    # Ensure timestamp column exists
    if 'timestamp' not in df.columns:
        first = df.columns[0]
        df.rename(columns={first: 'timestamp'}, inplace=True)
    # Sort by timestamp
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except Exception:
        pass
    df = df.sort_values('timestamp')
    return df


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--parquet', required=True)
    p.add_argument('--mode', choices=['stdout', 'websocket', 'kafka'], default='stdout')
    p.add_argument('--speed', type=float, default=1.0, help='speed multiplier (1.0 = real time)')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--bootstrap', default='localhost:9092')
    p.add_argument('--topic', default='ticks')
    args = p.parse_args(argv)

    df = load_parquet(args.parquet)

    if args.mode == 'stdout':
        asyncio.run(stdout_replay(df, args.speed))
    elif args.mode == 'websocket':
        asyncio.run(websocket_server(df, args.host, args.port, args.speed))
    else:
        asyncio.run(kafka_replay(df, args.bootstrap, args.topic, args.speed))


if __name__ == '__main__':
    import sys
    raise SystemExit(main())
