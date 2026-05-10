"""
Download Binance monthly trade/candlestick files from Binance public bucket or GitHub repo.
Usage:
  python tools/ingest/binance_monthly_download.py --symbol BTCUSDT --year 2023 --month 01 --out-dir data/binance

Notes:
- Binance publishes public data on GitHub: https://github.com/binance/binance-public-data
- This script tries a few known sources; adjust URLs if needed.
"""
from __future__ import annotations
import argparse
import os
import zipfile
from urllib.error import HTTPError
from urllib.request import urlretrieve

SOURCES = [
    # Binance Vision monthly archives.
    # Expected shape:
    #   .../data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip
    #   .../data/spot/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-01.zip
    "https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-{year}-{month}.zip",
    "https://data.binance.vision/data/spot/monthly/aggTrades/{symbol}/{symbol}-aggTrades-{year}-{month}.zip",
]


def download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    try:
        urlretrieve(url, dest)
    except HTTPError:
        raise


def try_sources(symbol: str, year: str, month: str, out_dir: str) -> str | None:
    month_str = month.zfill(2)
    for template in SOURCES:
        url = template.format(symbol=symbol, year=year, month=month_str)
        fname = os.path.join(out_dir, os.path.basename(url))
        try:
            download(url, fname)
            return fname
        except Exception as e:
            print(f"Failed: {url} -> {e}")
    return None


def extract_if_zip(path: str, out_dir: str) -> list[str]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as z:
            z.extractall(out_dir)
            return z.namelist()
    return [path]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", required=True)
    p.add_argument("--year", required=True)
    p.add_argument("--month", required=True)
    p.add_argument("--out-dir", default="data/binance")
    args = p.parse_args(argv)

    out_dir = os.path.join(args.out_dir, args.symbol, args.year + args.month)
    os.makedirs(out_dir, exist_ok=True)

    downloaded = try_sources(args.symbol, args.year, args.month, out_dir)
    if not downloaded:
        print("No source succeeded. Please adjust SOURCES or download manually.")
        return 1

    files = extract_if_zip(downloaded, out_dir)
    print("Extracted:", files)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
