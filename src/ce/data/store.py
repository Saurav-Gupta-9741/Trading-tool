"""Parquet store + DuckDB access, and the one function the rest of the code uses to get a dataset."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ce.config import SETTINGS
from ce.data.clean import clean_prices

log = logging.getLogger(__name__)
TABLES = ("prices", "corp_actions", "index", "macro", "sectors", "meta", "results_calendar", "source")


def clean_dir(source: str) -> Path:
    p = SETTINGS.data_dir / "clean" / source
    p.mkdir(parents=True, exist_ok=True)
    return p


def save(data: dict, source: str) -> None:
    d = clean_dir(source)
    for k, v in data.items():
        if isinstance(v, pd.DataFrame):
            v.to_parquet(d / f"{k}.parquet", index=False)


def load(source: str) -> dict:
    d = clean_dir(source)
    out = {k: pd.read_parquet(d / f"{k}.parquet") for k in TABLES if (d / f"{k}.parquet").exists()}
    if "prices" not in out:
        raise FileNotFoundError(f"no clean data for source '{source}' in {d}; run `ce download` or `ce demo` first")
    return out


def duck(source: str):
    """DuckDB connection with each parquet table registered as a view, for ad-hoc SQL."""
    import duckdb

    con = duckdb.connect()
    for p in clean_dir(source).glob("*.parquet"):
        con.execute(f"CREATE VIEW {p.stem} AS SELECT * FROM read_parquet('{p.as_posix()}')")
    return con


def build_synthetic(mode: str = "planted", n_stocks: int = 120, seed: int = 7, **kw) -> dict:
    from ce.data.synthetic import make_market

    d = make_market(n_stocks=n_stocks, mode=mode, seed=seed, **kw)
    d["prices"], acts, rep = clean_prices(d["prices"])
    log.info("synthetic %s: %s rows, %s corporate actions, checks %s", mode, len(d["prices"]), len(acts), rep.issues)
    d["corp_actions"] = acts
    return d


CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def sector_map(symbols=None) -> pd.DataFrame:
    """symbol -> sector. data/sectors.csv overrides config/nifty100_sectors.csv; unknown symbols get 'UNKNOWN'."""
    for p in (SETTINGS.data_dir / "sectors.csv", CONFIG_DIR / "nifty100_sectors.csv"):
        if p.exists():
            m = pd.read_csv(p)[["symbol", "sector"]].drop_duplicates("symbol")
            break
    else:
        m = pd.DataFrame(columns=["symbol", "sector"])
    if symbols is None:
        return m.reset_index(drop=True)
    out = pd.DataFrame({"symbol": pd.Series(symbols, dtype=str)}).merge(m, on="symbol", how="left")
    out["sector"] = out["sector"].fillna("UNKNOWN")
    return out


def fallback_symbols() -> list[str]:
    """Current Nifty 100 list for the yfinance fallback (data/nifty100_symbols.txt overrides the config file)."""
    p = SETTINGS.data_dir / "nifty100_symbols.txt"
    if p.exists():
        return p.read_text().split()
    c = CONFIG_DIR / "nifty100_sectors.csv"
    if not c.exists():
        return []
    m = pd.read_csv(c)
    return m.loc[m["group"].isin(["NIFTY50", "NEXT50"]), "symbol"].tolist()


def build_real(start: str = "2010-01-01", end: str | None = None, fallback_symbols: list[str] | None = None) -> dict:
    """Download NSE bhavcopy (primary) or yfinance (fallback), clean, and add index / macro / sector series."""
    from ce.data import download as dl

    source_used = "nse_bhavcopy"
    try:
        raw = dl.download_bhavcopy(start, end)
        acts = dl.download_corporate_actions(start, end)
    except Exception as e:
        log.warning("NSE bhavcopy unavailable (%s); falling back to yfinance (survivorship-biased)", e)
        raw, acts = pd.DataFrame(), None
    if raw.empty:
        if not fallback_symbols:
            raise RuntimeError("NSE unreachable and no fallback symbol list given (see data/nifty100_symbols.txt)")
        raw = dl.download_yf_prices(fallback_symbols, start)
        source_used = "yfinance_fixed_list_SURVIVORSHIP_BIASED"
    prices, acts, rep = clean_prices(raw, acts)
    mac = dl.download_yf(dl.MACRO_TICKERS, start)
    index = mac[["date", "nifty50"]].rename(columns={"nifty50": "close"}).dropna()
    macro = mac[["date", "vix", "usdinr", "crude"]]
    sec = dl.download_yf(dl.SECTOR_TICKERS, start)
    meta = sector_map(prices["symbol"].unique())
    try:
        rc = dl.download_results_calendar(start, end or pd.Timestamp.today().strftime("%Y-%m-%d"))
    except Exception as e:
        log.warning("results calendar unavailable: %s", e)
        rc = pd.DataFrame(columns=["symbol", "date"])
    data = {"prices": prices, "corp_actions": acts, "index": index, "macro": macro, "sectors": sec, "meta": meta,
            "results_calendar": rc, "source": pd.DataFrame({"source": [source_used], "checks": [str(rep.issues)]})}
    return data
