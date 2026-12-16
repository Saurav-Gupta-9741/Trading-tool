"""Real-data downloaders (personal research use only, per the plan's data-terms rule).

Primary: NSE "sec_bhavdata_full" daily files via ``nselib`` (all EQ-series stocks, with delivery %), cached one parquet
per day so a rerun only fetches new days. This gives the whole market, which the point-in-time universe needs.
Fallback: yfinance for a ticker list (survivorship-biased; reports are stamped so) and for index / USD-INR / crude.

NOTE: these functions could not be exercised on the build machine (NSE and Yahoo hosts were blocked there). They follow
nselib 2.5 / yfinance 1.8 APIs; run ``ce download --check`` on your laptop first.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from ce.config import SETTINGS

log = logging.getLogger(__name__)

BHAV_MAP = {"SYMBOL": "symbol", "DATE1": "date", "OPEN_PRICE": "open", "HIGH_PRICE": "high", "LOW_PRICE": "low",
            "CLOSE_PRICE": "close", "TTL_TRD_QNTY": "volume", "DELIV_PER": "delivery_pct", "TURNOVER_LACS": "turnover_lacs"}

# Yahoo symbols for the macro / cross-market layer
MACRO_TICKERS = {"nifty50": "^NSEI", "vix": "^INDIAVIX", "usdinr": "INR=X", "crude": "BZ=F"}
SECTOR_TICKERS = {"BANK": "^NSEBANK", "IT": "^CNXIT", "AUTO": "^CNXAUTO", "PHARMA": "^CNXPHARMA",
                  "FMCG": "^CNXFMCG", "METAL": "^CNXMETAL", "ENERGY": "^CNXENERGY", "INFRA": "^CNXINFRA",
                  # the next two Yahoo tickers could not be checked from the build machine; a ticker that returns
                  # nothing is skipped and its sector simply has no rs_sector_60 feature
                  "REALTY": "^CNXREALTY", "FIN_SERVICES": "NIFTY_FIN_SERVICE.NS"}


def _raw_dir() -> Path:
    p = SETTINGS.data_dir / "raw" / "bhav"
    p.mkdir(parents=True, exist_ok=True)
    return p


def fetch_bhavcopy_day(day: pd.Timestamp, pause: float = 0.6) -> pd.DataFrame | None:
    out = _raw_dir() / f"{day:%Y%m%d}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    from nselib import capital_market  # imported lazily: optional dependency

    try:
        df = capital_market.bhav_copy_with_delivery(day.strftime("%d-%m-%Y"))
    except Exception as e:  # holiday or not yet published
        log.debug("no bhavcopy for %s: %s", day.date(), e)
        return None
    finally:
        time.sleep(pause)  # be polite to NSE
    df = df[df["SERIES"] == "EQ"].rename(columns=BHAV_MAP)
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%Y")
    df["delivery_pct"] = pd.to_numeric(df["delivery_pct"], errors="coerce") / 100
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["traded_value"] = pd.to_numeric(df["turnover_lacs"], errors="coerce") * 1e5
    df = df[["date", "symbol", "open", "high", "low", "close", "volume", "delivery_pct", "traded_value"]]
    df.to_parquet(out, index=False)
    return df


def download_bhavcopy(start: str = "2010-01-01", end: str | None = None) -> pd.DataFrame:
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    frames = [f for d in pd.bdate_range(start, end) if (f := fetch_bhavcopy_day(d)) is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def download_corporate_actions(start: str = "2010-01-01", end: str | None = None) -> pd.DataFrame:
    """Splits and bonuses from NSE. Parsed into (symbol, ex_date, ratio)."""
    from nselib import capital_market

    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    frames = []
    for y0 in pd.date_range(start, end, freq="YS"):
        y1 = min(y0 + pd.DateOffset(years=1) - pd.Timedelta(days=1), pd.Timestamp(end))
        try:
            frames.append(capital_market.corporate_actions_for_equity(y0.strftime("%d-%m-%Y"), y1.strftime("%d-%m-%Y")))
        except Exception as e:
            log.warning("corporate actions %s: %s", y0.year, e)
        time.sleep(1)
    if not frames:
        return pd.DataFrame(columns=["symbol", "ex_date", "ratio", "kind"])
    raw = pd.concat(frames, ignore_index=True)
    return parse_corporate_actions(raw)


def parse_corporate_actions(raw: pd.DataFrame) -> pd.DataFrame:
    import re

    rows = []
    for r in raw.itertuples():
        subj = str(getattr(r, "subject", "")).lower()
        ex = pd.to_datetime(getattr(r, "exDate", None), errors="coerce", dayfirst=True)
        if pd.isna(ex):
            continue
        m = re.search(r"from (?:rs|re)\.?\s*([\d.]+).*?to (?:rs|re)\.?\s*([\d.]+)", subj)
        if "split" in subj and m:
            ratio = float(m.group(1)) / float(m.group(2))
            rows.append({"symbol": r.symbol, "ex_date": ex, "ratio": ratio, "kind": "split"})
            continue
        m = re.search(r"bonus\s*(\d+)\s*:\s*(\d+)", subj)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            rows.append({"symbol": r.symbol, "ex_date": ex, "ratio": (a + b) / b, "kind": "bonus"})
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "ratio", "kind"])


def download_results_calendar(start: str, end: str) -> pd.DataFrame:
    """Board meetings for financial results, for the 'skip 2 days before results' filter."""
    from nselib import capital_market

    df = capital_market.event_calendar_for_equity(pd.Timestamp(start).strftime("%d-%m-%Y"),
                                                  pd.Timestamp(end).strftime("%d-%m-%Y"))
    df.columns = [c.lower() for c in df.columns]
    purpose = df.get("purpose", pd.Series("", index=df.index)).astype(str).str.lower()
    df = df[purpose.str.contains("result")]
    return pd.DataFrame({"symbol": df["symbol"], "date": pd.to_datetime(df["date"], dayfirst=True, errors="coerce")})


def download_yf(tickers: dict[str, str], start: str = "2010-01-01") -> pd.DataFrame:
    import yfinance as yf

    out = {}
    for name, t in tickers.items():
        h = yf.Ticker(t).history(start=start, auto_adjust=True)
        if not h.empty:
            out[name] = h["Close"].tz_localize(None) if h.index.tz is not None else h["Close"]
    df = pd.DataFrame(out)
    df.index.name = "date"
    return df.reset_index()


def download_yf_prices(symbols: list[str], start: str = "2010-01-01") -> pd.DataFrame:
    """Fallback only. Adjusted prices for a fixed ticker list. Survivorship-biased."""
    import yfinance as yf

    frames = []
    for s in symbols:
        h = yf.Ticker(f"{s}.NS").history(start=start, auto_adjust=True)
        if h.empty:
            continue
        h = h.reset_index().rename(columns=str.lower)
        h["date"] = pd.to_datetime(h["date"]).dt.tz_localize(None)
        h["symbol"] = s
        h["delivery_pct"] = float("nan")
        h["traded_value"] = h["close"] * h["volume"]
        frames.append(h[["date", "symbol", "open", "high", "low", "close", "volume", "delivery_pct", "traded_value"]])
    return pd.concat(frames, ignore_index=True)
