"""Central bank policy rates (BIS, dataflow WS_CBPOL), daily, for FX carry.

Source: Bank for International Settlements, "Central bank policy rates" (https://data.bis.org/topics/CBPOL), via the
open data package https://github.com/datasets/central-bank-policy-rates (``data/daily.csv``: date, country_code,
country, rate in per cent a year; rebuilt weekly from the BIS bulk file). BIS terms: use is unrestricted provided
the BIS is cited as the source, use must not imply BIS endorsement, and a commercial product must not charge extra
for including the statistics. Credit: Bank for International Settlements.

Where a central bank sets a range (the Fed), BIS gives the midpoint. Some series are every calendar day, others
working days only: ``rates_wide`` forward-fills onto every calendar day, and ``rates_known`` shifts by one day so
that a rate is used only from the day AFTER the date BIS gives it (no same-day look-ahead on decision days).

Run: ``python -m ce.data.policy_rates RAW_DIR`` downloads daily.csv into RAW_DIR.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/datasets/central-bank-policy-rates/main/data/daily.csv"
USER_AGENT = "research-client/1.0"
# Currency -> BIS country code (euro: the euro area series, from 1999).
G10 = {"USD": "US", "EUR": "XM", "JPY": "JP", "GBP": "GB", "CHF": "CH", "AUD": "AU", "NZD": "NZ", "CAD": "CA",
       "SEK": "SE", "NOK": "NO"}


def download(raw_dir: Path) -> Path:
    import requests

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, headers={"User-Agent": USER_AGENT}, timeout=120)
    r.raise_for_status()
    p = raw_dir / "daily.csv"
    p.write_bytes(r.content)
    return p


def read_daily(path: Path, currencies: dict = G10) -> pd.DataFrame:
    """daily.csv -> long (date, currency, rate) for the mapped currencies; bad rows dropped."""
    df = pd.read_csv(path, dtype={"country_code": str})
    need = {"date", "country_code", "rate"}
    if not need <= set(df.columns):
        raise ValueError(f"{path}: columns {list(df.columns)}, need {sorted(need)}")
    inv = {v: k for k, v in currencies.items()}
    df = df[df["country_code"].isin(inv)].copy()
    df["currency"] = df["country_code"].map(inv)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df = df.dropna(subset=["date", "rate"])
    return (df[["date", "currency", "rate"]].drop_duplicates(["date", "currency"], keep="last")
            .sort_values(["currency", "date"]).reset_index(drop=True))


def rates_wide(long: pd.DataFrame, end=None) -> pd.DataFrame:
    """Long rates -> calendar-day x currency, forward-filled (a rate holds until BIS gives the next one)."""
    w = long.pivot(index="date", columns="currency", values="rate").sort_index()
    end = pd.Timestamp(end) if end is not None else w.index.max()
    idx = pd.date_range(w.index.min(), end, freq="D")
    return w.reindex(idx).ffill()


def rates_known(wide: pd.DataFrame) -> pd.DataFrame:
    """The rate usable on each day: the one BIS dates the day before (shift by one calendar day)."""
    return wide.shift(1, freq="D").reindex(wide.index)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ce.data.policy_rates")
    ap.add_argument("raw_dir")
    a = ap.parse_args(argv)
    print(download(Path(a.raw_dir)))


if __name__ == "__main__":
    main()
