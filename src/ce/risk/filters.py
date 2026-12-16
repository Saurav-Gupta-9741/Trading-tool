"""Portfolio filters: VIX pause, sector cap, results blackout.

Results blackout (plan section 10): skip a signal when the company's results board meeting falls on the decision day
or within the next `days` trading days, because the position would be open through the announcement. Board meeting
dates for results must be announced at least two working days ahead (SEBI LODR, regulation 29), so a two-day window
uses only dates that were public when the decision was made.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vix_paused(vix_pct: float, threshold: float = 0.90) -> bool:
    return vix_pct == vix_pct and vix_pct > threshold  # NaN -> not paused


def sector_full(open_sectors: list[str], sector: str, cap: int = 2) -> bool:
    return open_sectors.count(sector) >= cap


def _trading_ordinal(d: np.ndarray, cal: np.ndarray) -> np.ndarray:
    """Position of each date (datetime64[D]) on the trading calendar `cal` (sorted, unique). A date that is not a
    trading day maps to the next trading day. Past the end of the calendar, weekdays (np.busday) stand in for
    trading days, since no exchange holidays are known there."""
    if len(cal) == 0:
        return np.busday_count(np.datetime64("1970-01-01"), np.busday_offset(d, 0, roll="forward"))
    idx = np.searchsorted(cal, d, side="left").astype(np.int64)
    beyond = d > cal[-1]
    if beyond.any():
        idx[beyond] = len(cal) + np.busday_count(cal[-1] + np.timedelta64(1, "D"), d[beyond])
    return idx


def results_blackout(rows: pd.DataFrame, calendar: pd.DataFrame | None, days: int = 2,
                     trading_days=None) -> np.ndarray:
    """Boolean array, one per row of `rows` (columns symbol, date): True when a results date for that symbol falls
    between the row's date and `days` trading days after it, both ends included.

    `trading_days`: the dates the market traded (e.g. the panel's dates), so exchange holidays are not counted.
    Dates after its last day are counted as business days; with no `trading_days` every date is (the old behaviour).
    A results date on a non-trading day counts as the next trading day."""
    out = np.zeros(len(rows), dtype=bool)
    if calendar is None or len(calendar) == 0 or len(rows) == 0:
        return out
    cal = calendar[["symbol", "date"]].dropna().copy()
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    r = rows[["symbol", "date"]].reset_index(drop=True).copy()
    r["date"] = pd.to_datetime(r["date"]).dt.normalize()
    r["_i"] = np.arange(len(r))
    m = r.merge(cal.rename(columns={"date": "res"}), on="symbol", how="inner")
    if m.empty:
        return out
    td = np.array([], dtype="datetime64[D]")
    if trading_days is not None and len(trading_days):
        td = np.unique(pd.to_datetime(pd.Series(np.asarray(trading_days))).dt.normalize().to_numpy("datetime64[D]"))
    d0, d1 = m["date"].to_numpy("datetime64[D]"), m["res"].to_numpy("datetime64[D]")
    gap = _trading_ordinal(d1, td) - _trading_ordinal(d0, td)
    hit = m.loc[(m["res"] >= m["date"]) & (gap <= days), "_i"].unique()
    out[hit] = True
    return out


def near_results(symbol: str, date: pd.Timestamp, calendar: pd.DataFrame | None, days: int = 2,
                 trading_days=None) -> bool:
    return bool(results_blackout(pd.DataFrame({"symbol": [symbol], "date": [date]}), calendar, days, trading_days)[0])
