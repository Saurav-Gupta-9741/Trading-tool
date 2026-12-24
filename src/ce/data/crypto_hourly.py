"""Crypto hourly bars (Binance spot, USDT pairs) for the intraday tests.

Source: Binance public bulk data (https://data.binance.vision, documented at
https://github.com/binance/binance-public-data): ``data/spot/monthly/klines/<SYMBOL>/1h/<SYMBOL>-1h-YYYY-MM.zip``,
headerless CSV rows in the same 12-column kline layout as the daily files (see ce.data.world_crypto). Open times are
milliseconds since 1970 UTC (microseconds from 2025 on; both handled). Times stay in UTC: a "day" is 00:00-24:00 UTC.

The coin list (``COINS_2020``) was written down from memory of the market-cap table on 1 Jan 2020, before any data
was read, so later winners are not in it (see reports/intraday_fx_plan.md).

Run: ``python -m ce.data.crypto_hourly RAW_DIR`` downloads the zips into RAW_DIR/<SYMBOL>/ (kept if already there).
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ce.data.world_crypto import _get, month_range, read_kline_zip

log = logging.getLogger(__name__)

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
COINS_2020 = ["BTC", "ETH", "XRP", "LTC", "EOS", "BNB", "XTZ", "ADA", "LINK", "XLM", "TRX"]
FIRST_MONTH = "2020-01"


def hourly_url(symbol: str, month: str) -> str:
    return f"{BASE_URL}/{symbol}/1h/{symbol}-1h-{month}.zip"


def download(raw_dir: Path, coins=COINS_2020, first: str = FIRST_MONTH, last: str | None = None,
             workers: int = 8) -> dict:
    """Monthly 1h zips of ``coins`` (USDT pairs) into ``raw_dir/<SYMBOL>/``; returns {symbol: files saved}."""
    import requests

    last = last or (pd.Timestamp.today().to_period("M") - 1).strftime("%Y-%m")
    raw_dir = Path(raw_dir)
    sess = requests.Session()
    jobs = [(f"{c}USDT", m) for c in coins for m in month_range(first, last)]

    def fetch(sym, m):
        p = raw_dir / sym / f"{sym}-1h-{m}.zip"
        if p.exists():
            return True
        blob = _get(sess, hourly_url(sym, m))
        if blob is None:
            return False
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
        return True

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda a: fetch(*a), jobs))
    return {f"{c}USDT": len(list((raw_dir / f"{c}USDT").glob("*.zip"))) for c in coins
            if (raw_dir / f"{c}USDT").exists()}


def hourly_frame(rows: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Kline rows -> time (bar open, UTC, naive), symbol, open, high, low, close, volume; bad rows dropped."""
    t = pd.to_numeric(rows["open_time"], errors="coerce").astype("float64")
    ms = np.where(t > 1e14, t / 1000.0, t)
    out = pd.DataFrame({"time": pd.to_datetime(ms, unit="ms", utc=True, errors="coerce").tz_localize(None)})
    out["time"] = out["time"].dt.floor("h")
    for c in ["open", "high", "low", "close", "volume"]:
        out[c] = pd.to_numeric(rows[c].to_numpy(), errors="coerce")
    out.insert(1, "symbol", symbol)
    ok = out["time"].notna() & (out[["open", "close"]] > 0).all(axis=1)
    return out[ok].drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)


def read_symbol(folder: Path) -> pd.DataFrame:
    parts = []
    for p in sorted(Path(folder).glob("*-1h-*.zip")):
        try:
            parts.append(read_kline_zip(p.read_bytes()))
        except Exception as e:  # a corrupt zip must not stop the build
            log.warning("skip %s: %s", p, e)
    if not parts:
        return pd.DataFrame(columns=["time", "symbol", "open", "high", "low", "close", "volume"])
    return hourly_frame(pd.concat(parts, ignore_index=True), folder.name.removesuffix("USDT"))


def load(raw_dir: Path, coins=COINS_2020) -> pd.DataFrame:
    """All coins' hourly bars, long format, sorted by symbol and time."""
    frames = [read_symbol(Path(raw_dir) / f"{c}USDT") for c in coins if (Path(raw_dir) / f"{c}USDT").exists()]
    frames = [f for f in frames if len(f)]
    if not frames:
        raise FileNotFoundError(f"no 1h kline zips under {raw_dir}")
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "time"]).reset_index(drop=True)


def day_table(bars: pd.DataFrame) -> pd.DataFrame:
    """Hourly bars -> one row per (symbol, UTC day) with complete 24 bars: o0 (00:00 open), o12 (12:00 open),
    c24 (23:00 bar's close = the day's last price). Days missing any hour are dropped (no window spans a hole)."""
    b = bars.copy()
    b["day"] = b["time"].dt.normalize()
    b["hour"] = b["time"].dt.hour
    full = b.groupby(["symbol", "day"])["hour"].transform("nunique") == 24
    b = b[full]
    o = b.pivot_table(index=["symbol", "day"], columns="hour", values="open", aggfunc="last")
    c = b.pivot_table(index=["symbol", "day"], columns="hour", values="close", aggfunc="last")
    out = pd.DataFrame({"o0": o[0], "o12": o[12], "c24": c[23]}).reset_index()
    return out.sort_values(["symbol", "day"]).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ce.data.crypto_hourly")
    ap.add_argument("raw_dir")
    ap.add_argument("--last", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(download(Path(a.raw_dir), last=a.last)))


if __name__ == "__main__":
    main()
