"""Load a US results calendar (symbol, date) from the SQLite file shipped in the PyPI package
``stocks-earnings-dates`` and save it as the ``results_calendar`` table of a clean data source.

The dates are SEC 8-K Item 2.02 filing dates (2003 onwards). A filing can come the day after the press release, so
features treat a result as known only from the filing date's close. The package states no licence: personal
research only (hard rule 10). It covers current S&P 500 / Nasdaq-100 members, so it shares the survivorship bias of
the world_us price set.

    python -m ce.data.earnings_dates /path/to/earnings.db world_us
"""
from __future__ import annotations

import argparse
import sqlite3

import pandas as pd

from ce.data.store import clean_dir
from ce.data.world import norm_symbol


def read_db(path: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query("SELECT Ticker AS symbol, Earnings_Date AS date FROM earnings", con)
    finally:
        con.close()
    df["symbol"] = df["symbol"].map(norm_symbol)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna().drop_duplicates().sort_values(["symbol", "date"]).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ce.data.earnings_dates")
    ap.add_argument("db")
    ap.add_argument("source")
    a = ap.parse_args(argv)
    cal = read_db(a.db)
    d = clean_dir(a.source)
    prices = pd.read_parquet(d / "prices.parquet", columns=["symbol"])
    syms = set(prices["symbol"].unique())
    kept = cal[cal["symbol"].isin(syms)]
    kept.to_parquet(d / "results_calendar.parquet", index=False)
    print(f"{len(kept)} results dates for {kept['symbol'].nunique()} of {len(syms)} stocks, "
          f"{kept['date'].min().date()} to {kept['date'].max().date()}")


if __name__ == "__main__":
    main()
