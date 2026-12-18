"""Point-in-time index membership (e.g. historical S&P 500 constituents) to cut survivorship bias in a universe.

A price file built from today's listings holds only stocks that still trade. Restricting each day's universe to the
stocks that were index members ON THAT DAY removes the survivors that were not yet (or never) members, the place where
survivorship flatters most (small and mid caps that later rallied). It cannot add back the members that later left
the index and are missing from the price file; ``coverage`` measures that hole.

Input files (CSV, anything else is an error):

* snapshot format: ``date, tickers`` (optionally ``count``): one row each time the member list changed, tickers
  comma-separated, as in the public lists fja05680/sp500 (MIT) and louissll/sp500-historical-constituents
  (CC BY-SA 4.0). The members on day t are the last row dated on or before t (an effective date, announced days
  before, so it is known at t). Before the first row nobody is a member.
* long format: ``date, symbol``: one row per member per snapshot date, same as-of rule.

Tickers in such lists are the symbol at the time (FB before 2022, META after). Price files carry today's symbol, so an
optional changes file (``date, change, ticker, previous_ticker`` with change == "ticker_change", as in louissll's
sp500_changes.csv) maps each listed ticker to the symbol it carries now by applying every later rename in date order.
That mapping only matches names; it decides nothing about which stock is picked.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _norm(s) -> str:
    return str(s).strip().upper().replace("/", "-").replace(".", "-").replace(" ", "")


def load_renames(path: str | Path | None) -> list[tuple[pd.Timestamp, str, str]]:
    """(date, previous, new) ticker changes in date order; [] when no file."""
    if not path:
        return []
    ch = pd.read_csv(path)
    ch.columns = [c.strip().lower() for c in ch.columns]
    need = {"date", "change", "ticker", "previous_ticker"}
    if not need <= set(ch.columns):
        raise ValueError(f"changes file {path} needs columns {sorted(need)}")
    ch = ch[ch["change"].astype(str).str.strip().str.lower() == "ticker_change"].dropna(subset=["previous_ticker"])
    ch = ch.assign(date=pd.to_datetime(ch["date"])).sort_values("date", kind="mergesort")
    return [(d, _norm(p), _norm(t)) for d, p, t in zip(ch["date"], ch["previous_ticker"], ch["ticker"])]


def _current(ticker: str, asof: pd.Timestamp, renames) -> str:
    for d, prev, new in renames:
        if d > asof and ticker == prev:
            ticker = new
    return ticker


def load_members(path: str | Path, changes: str | Path | None = None) -> pd.DataFrame:
    """Long frame (date, symbol) of snapshot dates and their members, symbols mapped to today's ticker."""
    raw = pd.read_csv(path, dtype=str)
    raw.columns = [c.strip().lower() for c in raw.columns]
    if "tickers" in raw.columns:
        rows = [(d, t) for d, ts in zip(raw["date"], raw["tickers"].fillna("")) for t in ts.split(",") if t.strip()]
        df = pd.DataFrame(rows, columns=["date", "symbol"])
    elif {"date", "symbol"} <= set(raw.columns):
        df = raw[["date", "symbol"]].dropna()
    else:
        raise ValueError(f"members file {path} needs columns date,tickers or date,symbol")
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = df["symbol"].map(_norm)
    renames = load_renames(changes)
    if renames:
        df["symbol"] = [_current(t, d, renames) for t, d in zip(df["symbol"], df["date"])]
    return df.drop_duplicates().sort_values(["date", "symbol"]).reset_index(drop=True)


def member_mask(rows: pd.DataFrame, members: pd.DataFrame) -> np.ndarray:
    """Boolean per row of ``rows`` (date, symbol): was the symbol a member on that date (as of the last snapshot on or
    before it)? Uses only snapshots dated on or before each row's date."""
    snaps = np.array(sorted(members["date"].unique()), dtype="datetime64[ns]")
    sets = {d: set(g) for d, g in members.groupby("date")["symbol"]}
    keys = [pd.Timestamp(d) for d in snaps]
    dates = pd.to_datetime(rows["date"]).to_numpy("datetime64[ns]")
    idx = np.searchsorted(snaps, dates, side="right") - 1
    out = np.zeros(len(rows), bool)
    syms = rows["symbol"].to_numpy()
    for i in np.unique(idx):
        if i < 0:
            continue
        sel = np.flatnonzero(idx == i)
        s = sets[keys[i]]
        out[sel] = [sy in s for sy in syms[sel]]
    return out


def coverage(members: pd.DataFrame, symbols, dates) -> pd.DataFrame:
    """Per date: members, members present in the price file, and the share present (how big the hole is)."""
    have = set(symbols)
    snaps = sorted(members["date"].unique())
    sets = {d: set(g) for d, g in members.groupby("date")["symbol"]}
    out = []
    for d in pd.to_datetime(pd.Index(dates)):
        i = np.searchsorted(np.array(snaps, dtype="datetime64[ns]"), np.datetime64(d), side="right") - 1
        if i < 0:
            continue
        m = sets[snaps[i]]
        out.append({"date": d, "members": len(m), "in_file": len(m & have)})
    df = pd.DataFrame(out)
    if not df.empty:
        df["share"] = df["in_file"] / df["members"]
    return df
