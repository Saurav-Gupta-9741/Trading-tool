"""Results-date features for the monthly rank model (reports/free_events_plan.md). Research only.

Both read only a results calendar (symbol, date of the filing) and prices known at the row's own close.

- ``ear``: earnings-announcement return. For a filing on day D (first trading day on or after the date), the stock's
  log return from the close two sessions before D to the close of the session after D, minus the index's. It exists
  only from the close of D+1 (the day after the date is public) and is held for ``hold`` trading days after that.
- ``eap``: earnings-announcement premium flag. 1 if a filing at least ``min_age`` calendar days old, moved on by
  364 days, falls in the next ``ahead`` calendar days; 0 if the stock has such an old filing but none projects into
  the window; NaN if it has none. The real next date is never read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ear_panel(prices: pd.DataFrame, index_close: pd.Series, calendar: pd.DataFrame, hold: int = 63) -> pd.DataFrame:
    """Per (date, symbol) value of the last usable announcement return; rows only where one is usable."""
    idx = np.log(index_close.astype(float))
    cal = calendar[["symbol", "date"]].dropna().copy()
    cal["date"] = pd.to_datetime(cal["date"])
    by_sym = {s: np.sort(g["date"].to_numpy("datetime64[ns]")) for s, g in cal.groupby("symbol")}
    out = []
    p = prices[prices["symbol"].isin(by_sym)][["date", "symbol", "close"]].sort_values(["symbol", "date"])
    for sym, g in p.groupby("symbol", sort=False):
        d = g["date"].to_numpy("datetime64[ns]")
        lc = np.log(g["close"].to_numpy(float))
        li = idx.reindex(pd.DatetimeIndex(d)).to_numpy(float)
        pos = np.unique(np.searchsorted(d, by_sym[sym], side="left"))
        pos = pos[(pos >= 2) & (pos + 1 < len(d))]             # need D-2 and D+1 in the file
        if not len(pos):
            continue
        val = (lc[pos + 1] - lc[pos - 2]) - (li[pos + 1] - li[pos - 2])
        known = pos + 1                                       # usable from the close of D+1
        cur = np.full(len(d), -1)
        cur[known] = np.arange(len(known))
        cur = np.maximum.accumulate(cur)                      # latest event known at or before each row
        k = np.arange(len(d))
        ok = cur >= 0
        age = np.where(ok, k - known[np.maximum(cur, 0)], 0)
        ok &= age <= hold
        v = np.full(len(d), np.nan)
        v[ok] = val[cur[ok]]
        keep = np.isfinite(v)
        out.append(pd.DataFrame({"date": d[keep], "symbol": sym, "ear": v[keep]}))
    if not out:
        return pd.DataFrame(columns=["date", "symbol", "ear"])
    return pd.concat(out, ignore_index=True)


def eap_flag(rows: pd.DataFrame, calendar: pd.DataFrame, ahead: int = 30, min_age: int = 300) -> pd.Series:
    """Expected-announcement flag for each row of ``rows`` (date, symbol), aligned to ``rows.index``."""
    cal = calendar[["symbol", "date"]].dropna().copy()
    cal["date"] = pd.to_datetime(cal["date"])
    by_sym = {s: np.sort(g["date"].to_numpy("datetime64[ns]")) for s, g in cal.groupby("symbol")}
    res = pd.Series(np.nan, index=rows.index, dtype=float)
    one = np.timedelta64(1, "D")
    for sym, g in rows.groupby("symbol", sort=False):
        ev = by_sym.get(sym)
        if ev is None:
            continue
        t = g["date"].to_numpy("datetime64[ns]")
        n_old = np.searchsorted(ev, t - min_age * one, side="right")   # filings at least min_age days old
        lo = np.searchsorted(ev, t + one - 364 * one, side="left")      # D + 364 > t
        hi = np.searchsorted(ev, t + ahead * one - 364 * one, side="right")  # D + 364 <= t + ahead
        hi = np.minimum(hi, n_old)                                       # only the old filings
        v = np.where(n_old > 0, (hi > lo).astype(float), np.nan)
        res.loc[g.index] = v
    return res


def blend(rows: pd.DataFrame, score: str, feature: str, out: str = "score_blend") -> pd.DataFrame:
    """Average of the day's percentile ranks of ``score`` and ``feature``; a missing feature gets rank 0.5."""
    r = rows.copy()
    g = r.groupby("date")
    fr = g[feature].rank(pct=True)
    r[out] = (g[score].rank(pct=True) + fr.fillna(0.5)) / 2
    return r
