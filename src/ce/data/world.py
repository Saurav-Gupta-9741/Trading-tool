"""Load a folder of per-stock daily OHLCV CSV files (one file per stock, e.g. a sparse clone of a public GitHub
dataset of US stocks) into the dict format the engine uses, as ONE region with one trading calendar.

Expected input (anything else in the folder is ignored):

* price files: one CSV per stock, named ``<SYMBOL>.csv`` anywhere under the folder, with columns Date, Open, High,
  Low, Close, Volume (any case; extra columns ignored). Prices must already be adjusted for splits (the loader does
  not look for splits, so no corporate actions are produced and none are guessed from crashes).
* optional symbol lists: CSVs with a Symbol and a Sector column (e.g. the NASDAQ screener lists, or the public S&P 500
  constituents list with "GICS Sector"). They give each stock its sector; stocks with no sector get "UNKNOWN".
  With no list at all every stock gets sector "ALL".

What is built:

* prices: date, symbol, open, high, low, close, volume, traded_value (close*volume), delivery_pct (NaN: no such data
  outside India). Rows with bad dates, missing or non-positive prices, negative volume or high/low that do not contain
  open/close are dropped (tiny float rounding is repaired instead).
* index: an equal-weight index of the kept stocks that ranked in the trailing top-N by traded value that day
  (``index_members``; sectors likewise). Day t's return is the mean of the stocks' close-to-close simple
  returns from day t-1 to day t (stocks that traded on both days only), so it uses same-day data and nothing later.
  open = yesterday's index close times the mean overnight (close t-1 to open t) simple return.
* macro: vix = 20-day realised volatility of that index, annualised in % (a proxy, not a real VIX); usdinr and crude
  are NaN.
* sectors: equal-weight sector indices built the same way; meta: symbol, sector (+ country when the list has it).

Survivorship: the stock universe is whatever the files contain. A dataset built from today's listings holds only
stocks that still trade, so backtests on it are flattered. The ``source`` table says so.

Run: ``python -m ce.data.world FOLDER --source world_us --top 500``
(Brazil: ``--format bovdb --source world_br``, see ``ce.data.world_bovdb``.)
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PRICE_COLS = ["open", "high", "low", "close"]
PRICE_FILE_COLS = {"date", "open", "high", "low", "close", "volume"}
SYMBOL_COLS = ("symbol", "ticker", "code")
SECTOR_COLS = ("gics sector", "sector")
COUNTRY_COLS = ("country",)
RET_CLIP = 0.25  # log-return clip for index / sector building (bad ticks should not move the whole index)


def norm_symbol(s) -> str:
    return str(s).strip().upper().replace("/", "-").replace(".", "-").replace(" ", "")


def _cols(path: Path) -> list[str]:
    try:
        return [c.strip().lower() for c in pd.read_csv(path, nrows=0).columns]
    except Exception:
        return []


def read_price_file(path: Path) -> tuple[pd.DataFrame, int]:
    """One stock's CSV -> clean rows (date, symbol, open, high, low, close, volume) and the number of rows dropped."""
    df = pd.read_csv(path, usecols=lambda c: c.strip().lower() in PRICE_FILE_COLS)
    return clean_price_frame(df, path.stem)


def clean_price_frame(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, int]:
    """Raw Date/Open/High/Low/Close/Volume rows of one stock (any case) -> clean rows and the number dropped."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    n0 = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    for c in PRICE_COLS + ["volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    ok = df["date"].notna() & df[PRICE_COLS].notna().all(axis=1) & (df[PRICE_COLS] > 0).all(axis=1)
    ok &= df["volume"].notna() & (df["volume"] >= 0) & np.isfinite(df[PRICE_COLS + ["volume"]]).all(axis=1)
    df = df[ok].copy()
    # high/low must contain open and close: repair float rounding (<0.5%), drop anything worse
    hi_need = df[["open", "close", "high"]].max(axis=1)
    lo_need = df[["open", "close", "low"]].min(axis=1)
    bad = (hi_need > df["high"] * 1.005) | (lo_need < df["low"] * 0.995) | (df["high"] < df["low"])
    df = df[~bad].copy()
    df["high"], df["low"] = hi_need[~bad], lo_need[~bad]
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    df.insert(1, "symbol", norm_symbol(symbol))
    return df[["date", "symbol", "open", "high", "low", "close", "volume"]].reset_index(drop=True), n0 - len(df)


def scan_folder(folder: Path) -> tuple[list[Path], list[Path]]:
    """Split the CSVs under ``folder`` into price files and symbol/sector lists by their header."""
    prices, lists = [], []
    for p in sorted(Path(folder).rglob("*.csv")):
        cols = set(_cols(p))
        if PRICE_FILE_COLS <= cols:
            prices.append(p)
        elif cols & set(SYMBOL_COLS) and cols & set(SECTOR_COLS):
            lists.append(p)
    return prices, lists


def read_sector_lists(paths: list[Path]) -> pd.DataFrame:
    """symbol -> sector (and country) from symbol lists; the first list that names a symbol wins."""
    out = []
    for p in paths:
        m = pd.read_csv(p, dtype=str)
        low = {c.strip().lower(): c for c in m.columns}
        sym = next(low[c] for c in SYMBOL_COLS if c in low)
        sec = next(low[c] for c in SECTOR_COLS if c in low)
        cty = next((low[c] for c in COUNTRY_COLS if c in low), None)
        f = pd.DataFrame({"symbol": m[sym].map(norm_symbol), "sector": m[sec].fillna("").str.strip(),
                          "country": m[cty].fillna("").str.strip() if cty else ""})
        out.append(f[f["symbol"] != ""])
    if not out:
        return pd.DataFrame(columns=["symbol", "sector", "country"])
    m = pd.concat(out, ignore_index=True)
    m["sector"] = m["sector"].replace("", np.nan)
    m["_has"] = m["sector"].notna()
    m = m.sort_values("_has", ascending=False, kind="stable").drop_duplicates("symbol").drop(columns="_has")
    m["sector"] = m["sector"].fillna("UNKNOWN").str.upper().str.replace(r"[^A-Z0-9]+", "_", regex=True).str.strip("_")
    return m.reset_index(drop=True)


def _ew_log_return(logret: pd.DataFrame) -> pd.Series:
    """Log return of an equal-weight basket rebalanced each day: log of the average simple return. (The average of
    the log returns is lower by about half the cross-sectional variance, several points a year.)"""
    return np.log1p(np.expm1(logret).mean(axis=1))


def ew_index(prices: pd.DataFrame, base: float = 1000.0, min_stocks: int = 1) -> pd.DataFrame:
    """Equal-weight index (date, open, close, n). Day t uses only closes/opens of day t and day t-1 (the previous
    date in the panel's own calendar); a stock missing on either day is left out of that day's average."""
    c = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    o = prices.pivot(index="date", columns="symbol", values="open").reindex(c.index)
    lc = np.log(c)
    r = lc.diff().clip(-RET_CLIP, RET_CLIP)
    ov = (np.log(o) - lc.shift(1)).clip(-RET_CLIP, RET_CLIP)
    n = r.notna().sum(axis=1)
    rm = _ew_log_return(r).where(n >= min_stocks, 0.0).fillna(0.0)
    om = _ew_log_return(ov).where(n >= min_stocks, 0.0).fillna(0.0)
    close = base * np.exp(rm.cumsum())
    open_ = close.shift(1).fillna(base) * np.exp(om)
    return pd.DataFrame({"date": c.index, "open": open_.to_numpy(), "close": close.to_numpy(),
                         "n": n.to_numpy()}).reset_index(drop=True)


def sector_series(prices: pd.DataFrame, meta: pd.DataFrame, base: float = 1000.0) -> pd.DataFrame:
    """date + one equal-weight index per sector, each built like ``ew_index`` (same-day returns only)."""
    p = prices.merge(meta[["symbol", "sector"]], on="symbol", how="inner")
    p = p[p["sector"] != "UNKNOWN"]
    days = pd.Index(sorted(prices["date"].unique()), name="date")
    out = {}
    for s, g in p.groupby("sector"):
        c = g.pivot(index="date", columns="symbol", values="close").reindex(days)
        r = _ew_log_return(np.log(c).diff().clip(-RET_CLIP, RET_CLIP)).fillna(0.0)
        out[s] = base * np.exp(r.cumsum())
    return pd.DataFrame(out, index=days).reset_index()


def _trailing_rank(frames: list[pd.DataFrame], rank_days: int, min_rows: int) -> pd.DataFrame:
    """date x symbol rank (1 = most liquid) by median traded value over the trailing ``rank_days`` days, using only
    data up to that day; NaN while a stock has fewer than ``min_rows`` rows (scaled down for short test sets)."""
    tv = pd.concat({f["symbol"].iat[0]: f.set_index("date")["close"] * f.set_index("date")["volume"] for f in frames},
                   axis=1).sort_index()
    liq = tv.rolling(rank_days, min_periods=max(1, min(min_rows, len(tv) // 2))).median()
    return liq.rank(axis=1, ascending=False, method="first")


def point_in_time_pool(frames: list[pd.DataFrame], top: int, rank_days: int = 252, min_rows: int = 60,
                       min_hit_days: int = 20, rank: pd.DataFrame | None = None) -> set[str]:
    """Symbols that ranked in the top ``top`` by median traded value over their trailing ``rank_days`` days (at least
    ``min_rows`` rows of them) on at least ``min_hit_days`` days (a rank won only while a bigger stock still lacked
    history does not count). Short test sets scale both minimums down.

    Each day's ranking uses only data up to that day, so a stock enters the pool for what it looked like then. The
    old rule ranked every stock by its traded value over the LAST year of the file: the 2010 pool then held the stocks
    that would be big in 2026 (future winners) and dropped those that were big in 2010 but faded, a look-ahead on top
    of the files' own survivorship."""
    if rank is None:
        rank = _trailing_rank(frames, rank_days, min_rows)
    hit = (rank <= top).sum(axis=0) >= max(1, min(min_hit_days, len(rank) // 4))
    return set(hit[hit].index)


def index_members(rank: pd.DataFrame, top: int) -> pd.DataFrame:
    """(date, symbol) rows that count in the index that day: the stocks ranked in the ``top`` on that day's trailing
    traded value. The pool holds every stock that was ever in the top, so an index of the whole pool would also
    average small, illiquid names on the days they were far outside it (and names only big later); this keeps the
    index to what was big then. Days before any stock has a rank (the warm-up) use every stock with a price."""
    warm = rank.notna().sum(axis=1) == 0
    m = rank.le(top)
    m.loc[warm] = True
    m = m.stack()
    m = m[m]
    return m.index.to_frame(index=False, name=["date", "symbol"])


def read_folder(folder: Path, workers: int = 4) -> tuple[list[pd.DataFrame], list[Path], int, int]:
    """Read every price file under ``folder``: (per-stock frames, symbol lists, files seen, bad rows dropped)."""
    price_files, lists = scan_folder(folder)
    if not price_files:
        raise FileNotFoundError(f"no price CSVs (Date, Open, High, Low, Close, Volume) under {folder}")
    dropped = 0
    frames = []

    def one(p):
        try:
            return read_price_file(p)
        except Exception as e:  # a corrupt file must not stop the whole build
            log.warning("skip %s: %s", p, e)
            return None, 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for df, nd in ex.map(one, price_files):
            if df is None:
                continue
            dropped += nd
            frames.append(df)
    return frames, lists, len(price_files), dropped


def build(folder: Path, start: str = "2010-01-01", end: str | None = None, top: int = 500, min_days: int = 2520,
          rank_days: int = 252, sector_files: list[Path] | None = None, workers: int = 4,
          region: str = "world_us") -> dict:
    """Read every price file under ``folder``, keep stocks with at least ``min_days`` rows in [start, end] that ranked
    in the ``top`` by trailing traded value on some day (``point_in_time_pool``), and build index / macro / sectors /
    meta."""
    frames, lists, n_files, dropped = read_folder(folder, workers)
    lists += [Path(p) for p in (sector_files or [])]
    note = (f"per-stock daily CSVs (pre-adjusted, yfinance-style) from {Path(folder).name}. SURVIVORSHIP-BIASED: only "
            f"stocks still listed when the dataset was made.")
    return build_from_frames(frames, read_sector_lists(lists), start, end, top, min_days, rank_days, region, note,
                             files=n_files, dropped=dropped, list_names=[p.name for p in lists])


def build_from_frames(frames: list[pd.DataFrame], sector_map: pd.DataFrame, start: str = "2010-01-01",
                      end: str | None = None, top: int = 500, min_days: int = 2520, rank_days: int = 252,
                      region: str = "world_us", note: str = "", files: int | None = None, dropped: int = 0,
                      list_names: list[str] | None = None) -> dict:
    """The shared part of every world loader. ``frames``: one clean frame per stock (date, symbol, open, high, low,
    close, volume, prices adjusted for splits); ``sector_map``: symbol, sector, country (may be empty); ``note``: what
    the data is and whether it is survivorship-biased, written into the ``source`` table."""
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end) if end else None
    kept = []
    for df in frames:
        df = df[(df["date"] >= t0) & ((df["date"] <= t1) if t1 is not None else True)]
        if len(df) >= min_days:
            kept.append(df)
    if not kept:
        raise RuntimeError(f"no stock has {min_days} good rows from {start}")
    # duplicate symbols (same ticker in two folders): keep the longer history
    kept.sort(key=len, reverse=True)
    seen, uniq = set(), []
    for f in kept:
        s = f["symbol"].iat[0]
        if s not in seen:
            seen.add(s)
            uniq.append(f)
    rank = _trailing_rank(uniq, rank_days, 60)
    keep = point_in_time_pool(uniq, top, rank_days, rank=rank)
    prices = pd.concat([f for f in uniq if f["symbol"].iat[0] in keep], ignore_index=True)
    prices["traded_value"] = prices["close"] * prices["volume"]
    prices["delivery_pct"] = np.nan
    prices = prices.sort_values(["symbol", "date"]).reset_index(drop=True)

    m = sector_map
    meta = pd.DataFrame({"symbol": sorted(keep)})
    if len(m):
        meta = meta.merge(m[["symbol", "sector", "country"]], on="symbol", how="left")
        meta["sector"] = meta["sector"].fillna("UNKNOWN")
        meta["country"] = meta["country"].fillna("")
    else:
        meta["sector"] = "ALL"
    members = index_members(rank[sorted(keep)], top).merge(prices[["date", "symbol"]], on=["date", "symbol"])
    in_index = prices.merge(members, on=["date", "symbol"])
    idx = ew_index(in_index)
    index = idx[["date", "open", "close"]]
    r = np.log(index["close"]).diff()
    vix = r.rolling(20, min_periods=15).std() * np.sqrt(252) * 100
    macro = pd.DataFrame({"date": index["date"], "vix": vix, "usdinr": np.nan, "crude": np.nan})
    sectors = sector_series(in_index, meta)

    from ce.data.clean import check_prices

    rep = check_prices(prices)
    info = {"region": region, "files": files if files is not None else len(frames), "symbol_lists": list_names or [],
            "stocks_with_enough_history": len(uniq), "symbols_kept": int(prices["symbol"].nunique()),
            "rows": int(len(prices)), "bad_rows_dropped": int(dropped),
            "first_date": str(prices["date"].min().date()), "last_date": str(prices["date"].max().date()),
            "stocks_ending_before_last_date": int((prices.groupby("symbol")["date"].max() < prices["date"].max()).sum()),
            "sectors": {k: int(v) for k, v in meta["sector"].value_counts().items()}, "data_checks": rep.issues}
    source = (f"{region}: {note} {info['first_date']} to {info['last_date']}, {info['symbols_kept']} stocks that were "
              f"in the top {top} by trailing traded value on some day. Index = equal-weight index of the stocks in the "
              f"trailing top {top} each day; vix = its 20-day realised vol (not a real VIX).")
    return {"prices": prices, "corp_actions": pd.DataFrame(columns=["symbol", "ex_date", "ratio", "kind"]),
            "index": index, "macro": macro, "sectors": sectors, "meta": meta,
            "results_calendar": pd.DataFrame(columns=["symbol", "date"]),
            "source": pd.DataFrame({"source": [source], "checks": [json.dumps(info, default=str)]}), "_info": info}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ce.data.world", description="build a world-region dataset from a "
                                 "folder of per-stock daily CSVs and save it under data/clean/<source>")
    ap.add_argument("folder")
    ap.add_argument("--source", default="world_us")
    ap.add_argument("--start", default=None, help="default: 2010-01-01 (csv), 2000-01-01 (bovdb)")
    ap.add_argument("--end", default=None)
    ap.add_argument("--top", type=int, default=None, help="pool: stocks in the top N by trailing traded value on some "
                    "day (default 500 csv, 150 bovdb)")
    ap.add_argument("--min-days", type=int, default=None, help="good rows needed in [start, end] (default 2520 = ~10 "
                    "years for csv, 756 for bovdb so that stocks delisted after 3 years stay in)")
    ap.add_argument("--sectors", nargs="*", default=[], help="extra symbol/sector CSVs")
    ap.add_argument("--format", default="csv", choices=["csv", "bovdb"],
                    help="csv: one file per stock (default); bovdb: Brazil BovDB v1 tables (see ce.data.world_bovdb)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from ce.data import store

    kw = {k: v for k, v in (("start", a.start), ("top", a.top), ("min_days", a.min_days)) if v is not None}
    if a.format == "bovdb":
        from ce.data import world_bovdb

        d = world_bovdb.build(Path(a.folder), end=a.end, sector_files=a.sectors, region=a.source, **kw)
    else:
        d = build(Path(a.folder), end=a.end, sector_files=a.sectors, region=a.source, **kw)
    info = d.pop("_info")
    store.save(d, a.source)
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
