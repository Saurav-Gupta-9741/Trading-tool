"""Event features (setting ``event_features``): what happened on the stock's recent unusual days.

High-volume days (both markets). Research on the high-volume return premium (Gervais, Kaniel and Mingelgrin, 2001)
finds that a stock whose trading spikes tends to drift up afterwards, and that the price move on such a day carries
more information than an ordinary day's. For each stock-day we look back ``event_window`` trading days for the
day with the largest volume surprise and record:

- ``hv_z``: that day's volume z-score (how unusual it was),
- ``hv_ret``: that day's close-to-close return net of the index (what the crowd did),
- ``hv_age``: trading days since it, as a share of the window (0 = today).

Results days (only where a results calendar is given, e.g. US dates from SEC 8-K Item 2.02 filings). A filing can
land the day after the press release, so the reaction is measured over two days ending on the filing date, and a
result counts as known only from that date's close. Only PAST results are used: no feature reads the next date.

- ``res_react``: the two-day return around the last result, net of the index, in units of the stock's ATR%,
- ``res_drift``: return since that result's close, net of the index (post-results drift),
- ``res_age``: trading days since the result, as a share of ``results_window``; NaN once older than that.

All windows come from settings; nothing reads a value after the close of the row's own date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HV_FEATURES = ["hv_z", "hv_ret", "hv_age"]
RES_FEATURES = ["res_react", "res_drift", "res_age"]
EVENT_FEATURES = HV_FEATURES + RES_FEATURES


def _last_argmax(z: np.ndarray, w: int) -> np.ndarray:
    """For each row, offset (0 = this row) of the largest finite z in the trailing w rows (ties: the most recent);
    -1 if the window holds no finite value."""
    zz = np.where(np.isfinite(z), z, -np.inf)
    pad = np.concatenate([np.full(w - 1, -np.inf), zz])
    win = np.lib.stride_tricks.sliding_window_view(pad, w)[:, ::-1]    # column 0 = this row
    off = win.argmax(1)
    return np.where(np.isfinite(win.max(1)), off, -1)


def add_event_features(f: pd.DataFrame, results_calendar: pd.DataFrame | None = None, event_window: int = 20,
                       results_window: int = 63) -> pd.DataFrame:
    """``f`` is the feature frame (needs symbol, date, close, volume_z, idx_ret_1 or index close, atr_pct)."""
    f = f.sort_values(["symbol", "date"]).reset_index(drop=True)
    r1 = np.log(f["close"]).groupby(f["symbol"]).diff()
    idx1 = f["idx_ret_1"] if "idx_ret_1" in f else 0.0
    ex1 = (r1 - idx1).to_numpy(float)
    vz = f["volume_z"].to_numpy(float)
    hv_z = np.full(len(f), np.nan)
    hv_ret = np.full(len(f), np.nan)
    hv_age = np.full(len(f), np.nan)
    for _, ix in f.groupby("symbol", sort=False).indices.items():
        ix = np.asarray(ix)
        off = _last_argmax(vz[ix], event_window)
        ok = off >= 0
        src = ix[np.where(ok, np.arange(len(ix)) - off, 0)]
        hv_z[ix[ok]] = vz[src[ok]]
        hv_ret[ix[ok]] = ex1[src[ok]]
        hv_age[ix[ok]] = off[ok] / event_window
    f["hv_z"], f["hv_ret"], f["hv_age"] = hv_z, hv_ret, hv_age

    for c in RES_FEATURES:
        f[c] = np.nan
    if results_calendar is None or not len(results_calendar):
        return f
    cal = results_calendar[["symbol", "date"]].dropna().copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal.drop_duplicates()
    lc = np.log(f["close"]).to_numpy(float)
    idx_lc = np.log(f["idx_close"]).to_numpy(float) if "idx_close" in f else np.zeros(len(f))
    atrp = f["atr_pct"].to_numpy(float)
    dates = f["date"].to_numpy("datetime64[ns]")
    by_sym = {s: np.sort(g["date"].to_numpy("datetime64[ns]")) for s, g in cal.groupby("symbol")}
    react = np.full(len(f), np.nan)
    drift = np.full(len(f), np.nan)
    age = np.full(len(f), np.nan)
    for sym, ix in f.groupby("symbol", sort=False).indices.items():
        ev = by_sym.get(sym)
        if ev is None or not len(ev):
            continue
        ix = np.asarray(ix)
        d = dates[ix]
        # map each event to the first trading row on or after it (a filing on a holiday counts the next session)
        pos = np.searchsorted(d, ev, side="left")
        pos = np.unique(pos[pos < len(ix)])
        if not len(pos):
            continue
        last = np.full(len(ix), -1)
        last[pos] = pos
        last = np.maximum.accumulate(last)                       # latest event row at or before each row
        has = last >= 0
        k = np.arange(len(ix))
        a = np.where(has, k - last, 0)
        keep = has & (a <= results_window)
        e = last[keep]
        b = np.maximum(e - 2, 0)                                  # close two sessions before the filing date
        ii = ix[keep]
        stock_move = lc[ix[e]] - lc[ix[b]]
        idx_move = idx_lc[ix[e]] - idx_lc[ix[b]]
        with np.errstate(invalid="ignore", divide="ignore"):
            react[ii] = (stock_move - idx_move) / atrp[ix[e]]
        drift[ii] = (lc[ii] - lc[ix[e]]) - (idx_lc[ii] - idx_lc[ix[e]])
        age[ii] = a[keep] / results_window
        no_base = (e - 2) < 0
        react[ii[no_base]] = np.nan
    f["res_react"], f["res_drift"], f["res_age"] = react, drift, age
    return f
