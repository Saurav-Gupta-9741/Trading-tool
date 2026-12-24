"""Crypto (Binance spot, USDT pairs) daily prices -> the engine's dict format, as one region ``world_crypto``.

Source: Binance public bulk data (https://data.binance.vision, files documented at
https://github.com/binance/binance-public-data), monthly zip files of daily klines per symbol:
``data/spot/monthly/klines/<SYMBOL>/1d/<SYMBOL>-1d-YYYY-MM.zip``. Each holds headerless CSV rows: open time, open,
high, low, close, base volume, close time, quote volume, trades, taker buy base, taker buy quote, ignore. Open times
are milliseconds since 1970 UTC (microseconds in newer files; both are handled).

Survivorship: the archive keeps the files of pairs Binance has since delisted (LUNA, FTT, WAVES, XMR, ...). The
candidate list below holds coins that were large on Binance at SOME time since 2017, delisted ones included; the pool
is then picked point in time (trailing traded value) by ``world.build_from_frames``, so a coin is in the pool for
what it looked like then, and a coin that later died stays in the backtest. The archive cannot be listed from here,
so coins outside the candidate list are not covered; the ``source`` table says how many candidates ended early.

Calendar: crypto trades every day. The model counts bars (21 bars = one month, 252 = one year), so weekend bars are
folded away (``weekdays_only``): Saturday and Sunday rows are dropped, and Monday's open (00:00 UTC Monday) already
carries the weekend move as the gap from Friday's close. No return is lost; weekend highs/lows and volume are.

A hole of more than 10 days in a pair's bars splits it into two symbols (SYM, SYM-2), so no return spans it.

Stablecoins, fiat pairs and leveraged tokens are not candidates (they are not "coins to rank").

Run: ``python -m ce.data.world_crypto RAW_DIR [--download]`` (downloads into RAW_DIR, then builds and saves
data/clean/world_crypto).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ce.data import world

log = logging.getLogger(__name__)

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
DAILY_URL = "https://data.binance.vision/data/spot/daily/klines"   # one zip per day, for the month not yet archived
USER_AGENT = "research-client/1.0"
FIRST_MONTH = "2017-08"
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
              "taker_base", "taker_quote", "ignore"]

# Coins that were large on Binance (USDT pair) at some time since 2017, written down before any data was read. Pairs
# that were later delisted or swapped (old token -> new ticker) are kept under their old symbol.
CANDIDATES = [
    "BTC", "ETH", "BNB", "XRP", "ADA", "DOGE", "SOL", "TRX", "DOT", "LTC", "BCH", "LINK", "XLM", "ETC", "EOS",
    "ATOM", "XMR", "NEO", "IOTA", "XTZ", "VET", "ALGO", "FIL", "AVAX", "UNI", "AAVE", "MATIC", "SHIB", "NEAR", "ICP",
    "FTM", "THETA", "AXS", "SAND", "MANA", "GRT", "CHZ", "EGLD", "HBAR", "KSM", "MKR", "COMP", "YFI", "SNX", "SUSHI",
    "CRV", "1INCH", "ZEC", "DASH", "ZIL", "ONT", "QTUM", "ICX", "BAT", "ENJ", "WAVES", "OMG", "NANO", "HOT", "IOST",
    "ONE", "RUNE", "CAKE", "GALA", "APE", "APT", "ARB", "OP", "PEPE", "SUI", "INJ", "LDO", "GMT", "DYDX", "FET",
    "LUNA", "FTT", "SRM", "KLAY", "BTT", "TOMO", "ANT", "MCO", "BCHABC", "BCHSV", "BCC", "VEN", "XEM", "LRC", "CELR",
    "ANKR", "TFUEL", "KAVA", "SXP", "RVN", "DENT", "WIN", "STX", "ROSE", "AR", "RNDR", "IMX", "WLD", "TIA", "SEI",
    "ORDI", "JASMY", "BONK", "WIF", "FLOKI", "TON", "PEOPLE",
]
STABLE_OR_FIAT = {"USDC", "BUSD", "TUSD", "PAX", "USDP", "USDS", "FDUSD", "DAI", "UST", "EUR", "GBP", "AUD", "TRY",
                  "BRL", "RUB", "BIDR", "IDRT", "UAH", "NGN", "ZAR", "USDSB", "SUSD", "AEUR", "EURI", "PAXG"}


def _is_leveraged(base: str) -> bool:
    return base.endswith(("UP", "DOWN", "BULL", "BEAR")) and base not in {"JUP", "SUP"}


def candidate_symbols(bases=CANDIDATES) -> list[str]:
    out = []
    for b in bases:
        b = b.upper()
        if b in STABLE_OR_FIAT or _is_leveraged(b):
            continue
        out.append(f"{b}USDT")
    return list(dict.fromkeys(out))


def month_range(first: str, last: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def kline_url(symbol: str, month: str) -> str:
    return f"{BASE_URL}/{symbol}/1d/{symbol}-1d-{month}.zip"


def daily_kline_url(symbol: str, day: str) -> str:
    return f"{DAILY_URL}/{symbol}/1d/{symbol}-1d-{day}.zip"


def download_daily(raw_dir: Path, symbols: list[str] | None = None, last: str | None = None,
                   workers: int = 12) -> dict:
    """Add the newest days that the monthly archive does not hold yet: for each symbol folder whose newest monthly
    zip is the month before ``last``'s month (or later), fetch the daily zips from the day after that month up to
    ``last`` (default: yesterday UTC; today's bar is not finished). Already-downloaded files are kept; a day with no
    file (not published yet) is skipped. Returns {symbol: daily files now in the folder}."""
    import requests

    raw_dir = Path(raw_dir)
    last_day = pd.Timestamp(last) if last else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    want_month = (last_day.to_period("M") - 1).strftime("%Y-%m")
    folders = [raw_dir / s for s in symbols] if symbols else sorted(p for p in raw_dir.iterdir() if p.is_dir())
    sess = requests.Session()
    jobs = []
    for f in folders:
        months = sorted(p.stem.rsplit("-1d-", 1)[-1] for p in f.glob("*-1d-????-??.zip"))
        if not months or months[-1] < want_month:
            continue        # no recent monthly file: the pair is not trading any more (or never was)
        first = (pd.Period(months[-1], "M") + 1).start_time
        for d in pd.date_range(first, last_day, freq="D"):
            jobs.append((f.name, d.strftime("%Y-%m-%d")))

    def fetch(sym, day):
        p = raw_dir / sym / f"{sym}-1d-{day}.zip"
        if p.exists():
            return True
        blob = _get(sess, daily_kline_url(sym, day), tries=2)
        if blob is None:
            return False
        p.write_bytes(blob)
        return True

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda a: fetch(*a), jobs))
    return {f.name: len(list(f.glob("*-1d-????-??-??.zip"))) for f in folders if f.exists()}


def _kline_files(folder: Path) -> list[Path]:
    """Monthly zips, plus daily zips of months that have no monthly zip yet (once Binance publishes the monthly file,
    the daily files of that month are ignored, so no day is read twice)."""
    files = sorted(Path(folder).glob("*.zip"))
    monthly = {p.stem.rsplit("-1d-", 1)[-1] for p in files if len(p.stem.rsplit("-1d-", 1)[-1]) == 7}
    return [p for p in files if len(p.stem.rsplit("-1d-", 1)[-1]) == 7 or p.stem.rsplit("-1d-", 1)[-1][:7] not in monthly]


def read_kline_zip(blob: bytes) -> pd.DataFrame:
    """One monthly zip -> rows of the kline CSV (header line, if any, skipped)."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        raw = z.read(name).decode("utf-8", "replace")
    df = pd.read_csv(io.StringIO(raw), header=None, names=KLINE_COLS, dtype=str)
    return df[pd.to_numeric(df["open_time"], errors="coerce").notna()]


def kline_frame(rows: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Kline rows -> Date/Open/High/Low/Close/Volume (UTC calendar date of the bar's open)."""
    t = pd.to_numeric(rows["open_time"], errors="coerce").astype("float64")
    unit_us = t > 1e14  # microseconds (newer files) vs milliseconds
    ms = np.where(unit_us, t / 1000.0, t)
    date = pd.to_datetime(ms, unit="ms", utc=True, errors="coerce").tz_localize(None).normalize()
    return pd.DataFrame({"Date": date, "Open": rows["open"].to_numpy(), "High": rows["high"].to_numpy(),
                         "Low": rows["low"].to_numpy(), "Close": rows["close"].to_numpy(),
                         "Volume": rows["volume"].to_numpy()})


def weekdays_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop Saturday/Sunday bars of a clean (date, ...) frame: Monday's open already carries the weekend move."""
    return df[pd.to_datetime(df["date"]).dt.day_of_week < 5].reset_index(drop=True)


def _get(session, url: str, tries: int = 3):
    for i in range(tries):
        try:
            r = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception as e:  # network hiccup: retry, then give up on this file
            if i == tries - 1:
                log.warning("failed %s: %s", url, e)
                return None
    return None


def download(raw_dir: Path, symbols: list[str] | None = None, first: str = FIRST_MONTH, last: str | None = None,
             workers: int = 12) -> dict:
    """Download the monthly daily-kline zips of ``symbols`` into ``raw_dir/<SYMBOL>/``. Each symbol is first probed
    at every January (and the first/last month) to find where its files are, then every month in that span is
    fetched. Already-downloaded files are kept. Returns {symbol: months saved}."""
    import requests

    last = last or (pd.Timestamp.today().to_period("M") - 1).strftime("%Y-%m")
    symbols = symbols or candidate_symbols()
    months = month_range(first, last)
    raw_dir = Path(raw_dir)
    s = requests.Session()

    def fetch(sym, m):
        p = raw_dir / sym / f"{sym}-1d-{m}.zip"
        if p.exists():
            return True
        blob = _get(s, kline_url(sym, m))
        if blob is None:
            return False
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
        return True

    probes = sorted({months[0], months[-1]} | {m for m in months if m.endswith("-01")})
    with ThreadPoolExecutor(max_workers=workers) as ex:
        hits = dict(zip([(sy, m) for sy in symbols for m in probes],
                        ex.map(lambda a: fetch(*a), [(sy, m) for sy in symbols for m in probes])))
        jobs = []
        for sy in symbols:
            got = [months.index(m) for m in probes if hits[(sy, m)]]
            if not got:
                continue
            lo, hi = max(0, min(got) - 12), min(len(months) - 1, max(got) + 12)
            jobs += [(sy, m) for m in months[lo: hi + 1] if m not in probes]
        list(ex.map(lambda a: fetch(*a), jobs))
    return {sy: len(list((raw_dir / sy).glob("*.zip"))) for sy in symbols if (raw_dir / sy).exists()}


MAX_GAP_DAYS = 10  # a longer hole in a pair's files (FTT: Nov 2022 -> Sep 2023) splits it into two symbols


def split_gaps(df: pd.DataFrame, max_gap_days: int = MAX_GAP_DAYS) -> list[pd.DataFrame]:
    """Split a clean frame where bars pause for more than ``max_gap_days`` calendar days, so that no return is measured
    across the pause: segments get symbols SYM, SYM-2, ..."""
    if df.empty:
        return []
    seg = (df["date"].diff().dt.days > max_gap_days).cumsum().to_numpy()
    sym = df["symbol"].iat[0]
    return [df[seg == k].assign(symbol=sym if k == 0 else f"{sym}-{k + 1}").reset_index(drop=True)
            for k in range(int(seg.max()) + 1)]


def read_symbol(folder: Path) -> tuple[pd.DataFrame | None, int]:
    """All monthly zips of one symbol folder -> clean weekday rows (``world.clean_price_frame``) and rows dropped."""
    parts = []
    for p in _kline_files(folder):
        try:
            parts.append(read_kline_zip(p.read_bytes()))
        except Exception as e:  # a corrupt zip must not stop the build
            log.warning("skip %s: %s", p, e)
    if not parts:
        return None, 0
    raw = kline_frame(pd.concat(parts, ignore_index=True), folder.name)
    raw = raw.drop_duplicates("Date", keep="last")
    df, dropped = world.clean_price_frame(raw, folder.name.removesuffix("USDT"))
    return weekdays_only(df), dropped


def build(raw_dir: Path, start: str = "2017-08-01", end: str | None = None, top: int = 40, min_days: int = 260,
          rank_days: int = 252, region: str = "world_crypto") -> dict:
    """Read every symbol folder under ``raw_dir`` and build the region (pool: at least ``min_days`` weekday rows and
    in the trailing top ``top`` by traded value on some day). The default 260 rows equals the engine's own age rule:
    a longer minimum TOTAL history would drop coins that died young (LUNA, FTT, ...), a survivorship look-ahead."""
    frames, dropped, n = [], 0, 0
    for d in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        base = d.name.removesuffix("USDT")
        if not d.name.endswith("USDT") or base in STABLE_OR_FIAT or _is_leveraged(base):
            continue
        n += 1
        df, nd = read_symbol(d)
        dropped += nd
        if df is not None and len(df):
            frames += split_gaps(df)
    if not frames:
        raise FileNotFoundError(f"no Binance kline zips under {raw_dir}")
    archive_last = max(f["date"].max() for f in frames)
    ended = sorted(f["symbol"].iat[0] for f in frames if f["date"].max() < archive_last - pd.Timedelta(days=7))
    note = (f"Binance spot daily klines, USDT pairs (data.binance.vision bulk archive), weekday bars (weekend moves "
            f"in Monday's open gap). Candidates: coins large on Binance at some time since 2017, delisted pairs kept "
            f"where the archive has them ({len(ended)} of {len(frames)} candidates found ended early). Volumes are "
            f"exchange-reported. Not survivorship-free: coins never listed on Binance or outside the candidate list "
            f"are missing.")
    d = world.build_from_frames(frames, pd.DataFrame(columns=["symbol", "sector", "country"]), start, end, top,
                                min_days, rank_days, region, note, files=n, dropped=dropped)
    kept = set(d["prices"]["symbol"].unique())
    d["_info"].update({"candidates_in_archive": len(frames), "candidates_ended_early": len(ended),
                       "ended_early_symbols": ended, "ended_early_in_pool": sorted(kept & set(ended)),
                       "weekday_bars": True})
    d["source"]["checks"] = [json.dumps(d["_info"], default=str)]
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ce.data.world_crypto")
    ap.add_argument("raw_dir")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--source", default="world_crypto")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--min-days", type=int, default=260)
    ap.add_argument("--end", default=None)
    ap.add_argument("--daily", action="store_true", help="also fetch the newest daily zips (month not archived yet)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.download:
        got = download(Path(a.raw_dir))
        print(json.dumps({"symbols_found": len(got), "months": sum(got.values())}))
    if a.daily:
        got = download_daily(Path(a.raw_dir))
        print(json.dumps({"symbols_with_daily_files": sum(1 for v in got.values() if v), "daily_files": sum(got.values())}))
    from ce.data import store

    d = build(Path(a.raw_dir), end=a.end, top=a.top, min_days=a.min_days, region=a.source)
    info = d.pop("_info")
    store.save(d, a.source)
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
