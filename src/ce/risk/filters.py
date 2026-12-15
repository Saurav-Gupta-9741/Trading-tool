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


def results_blackout(rows: pd.DataFrame, calendar: pd.DataFrame | None, days: int = 2) -> np.ndarray:
    """Boolean array, one per row of `rows` (columns symbol, date): True when a results date for that symbol falls
    between the row's date and `days` business days after it, both ends included."""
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
    gap = np.busday_count(m["date"].to_numpy("datetime64[D]"), m["res"].to_numpy("datetime64[D]"))
    hit = m.loc[(m["res"] >= m["date"]) & (gap <= days), "_i"].unique()
    out[hit] = True
    return out


def near_results(symbol: str, date: pd.Timestamp, calendar: pd.DataFrame | None, days: int = 2) -> bool:
    return bool(results_blackout(pd.DataFrame({"symbol": [symbol], "date": [date]}), calendar, days)[0])
