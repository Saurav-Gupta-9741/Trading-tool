"""Portfolio filters: VIX pause, sector cap, results blackout."""
from __future__ import annotations

import pandas as pd


def vix_paused(vix_pct: float, threshold: float = 0.90) -> bool:
    return vix_pct == vix_pct and vix_pct > threshold  # NaN -> not paused


def sector_full(open_sectors: list[str], sector: str, cap: int = 2) -> bool:
    return open_sectors.count(sector) >= cap


def near_results(symbol: str, date: pd.Timestamp, calendar: pd.DataFrame, days: int = 2) -> bool:
    if calendar is None or calendar.empty:
        return False
    c = calendar[calendar["symbol"] == symbol]["date"]
    bd = pd.bdate_range(date, periods=days + 1)
    return bool(c.isin(bd).any())
