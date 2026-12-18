"""Features. Every value at row (symbol, t) uses only data up to the close of day t.

Rolling windows look backwards only; nothing here calls shift(-k). The leakage suite checks this by recomputing features
on data truncated at t and asserting identical values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "vol_20", "vol_ratio", "atr_pct", "rsi_14", "dist_ma50",
    "dist_ma200", "dist_hi252", "volume_z", "deliv_z", "rs_index_20", "rs_index_60", "rs_sector_60",
    "idx_ret_20", "idx_above_ma200", "vix_pct", "xs_rank_20", "xs_rank_60", "gap_1",
]


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def expanding_pct_rank(s: pd.Series, min_periods: int = 250) -> pd.Series:
    """Percentile of today's value among all values up to today (no look-ahead)."""
    vals = s.to_numpy()
    out = np.full(len(vals), np.nan)
    hist: list[float] = []
    import bisect

    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        bisect.insort(hist, v)
        if len(hist) >= min_periods:
            out[i] = bisect.bisect_right(hist, v) / len(hist)
    return pd.Series(out, index=s.index)


def market_features(index: pd.DataFrame, macro: pd.DataFrame | None) -> pd.DataFrame:
    m = index[["date", "close"]].rename(columns={"close": "idx_close"}).sort_values("date").copy()
    lc = np.log(m["idx_close"])
    m["idx_ret_1"] = lc.diff(1)
    m["idx_ret_5"] = lc.diff(5)
    m["idx_ret_20"] = lc.diff(20)
    m["idx_ret_60"] = lc.diff(60)
    m["idx_above_ma200"] = (m["idx_close"] > m["idx_close"].rolling(200, min_periods=200).mean()).astype(float)
    m.loc[m["idx_close"].rolling(200, min_periods=200).mean().isna(), "idx_above_ma200"] = np.nan
    if macro is not None and "vix" in macro:
        mm = macro[["date", "vix"]].sort_values("date")
        mm["vix_pct"] = expanding_pct_rank(mm["vix"])
        m = m.merge(mm[["date", "vix", "vix_pct"]], on="date", how="left")
    else:
        m["vix"] = np.nan
        m["vix_pct"] = np.nan
    return m


def stock_features(g: pd.DataFrame, atr_window: int = 14) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    lc = np.log(g["close"])
    r1 = lc.diff()
    f = pd.DataFrame({"date": g["date"].values, "symbol": g["symbol"].values}, index=g.index)
    for k in (1, 5, 20, 60, 120):
        f[f"ret_{k}"] = lc.diff(k)
    f["vol_20"] = r1.rolling(20, min_periods=20).std()
    f["vol_ratio"] = f["vol_20"] / r1.rolling(120, min_periods=120).std()
    a = atr(g, atr_window)
    f["atr"] = a
    f["atr_pct"] = a / g["close"]
    f["rsi_14"] = rsi(g["close"])
    f["dist_ma50"] = g["close"] / g["close"].rolling(50, min_periods=50).mean() - 1
    f["dist_ma200"] = g["close"] / g["close"].rolling(200, min_periods=200).mean() - 1
    f["dist_hi252"] = g["close"] / g["high"].rolling(252, min_periods=252).max() - 1
    lv = np.log(g["volume"].clip(lower=1))
    f["volume_z"] = (lv - lv.rolling(60, min_periods=60).mean()) / lv.rolling(60, min_periods=60).std()
    if "delivery_pct" in g and g["delivery_pct"].notna().any():
        d = g["delivery_pct"]
        f["deliv_z"] = (d - d.rolling(60, min_periods=60).mean()) / d.rolling(60, min_periods=60).std()
    else:
        f["deliv_z"] = np.nan
    f["gap_1"] = np.log(g["open"] / g["close"].shift(1))
    f["close"] = g["close"].values
    return f


def build_features(prices: pd.DataFrame, index: pd.DataFrame, macro: pd.DataFrame | None = None,
                   sectors: pd.DataFrame | None = None, meta: pd.DataFrame | None = None,
                   atr_window: int = 14, event_features: bool = False,
                   results_calendar: pd.DataFrame | None = None, event_window: int = 20,
                   results_window: int = 63, sector_features: bool = False, breadth_features: bool = False,
                   sector_opts: dict | None = None, breadth_opts: dict | None = None) -> pd.DataFrame:
    parts = [stock_features(g, atr_window) for _, g in prices.groupby("symbol", sort=False)]
    f = pd.concat(parts, ignore_index=True)
    m = market_features(index, macro)
    f = f.merge(m, on="date", how="left")
    f["rs_index_20"] = f["ret_20"] - f["idx_ret_20"]
    f["rs_index_60"] = f["ret_60"] - f["idx_ret_60"]
    f["sector"] = "UNKNOWN"
    f["rs_sector_60"] = np.nan
    if meta is not None and "sector" in meta:
        f = f.drop(columns="sector").merge(meta[["symbol", "sector"]], on="symbol", how="left")
        f["sector"] = f["sector"].fillna("UNKNOWN")
        if sectors is not None:
            s = sectors.sort_values("date").set_index("date")
            s60 = np.log(s).diff(60).reset_index().melt(id_vars="date", var_name="sector", value_name="sec_ret_60")
            f = f.merge(s60, on=["date", "sector"], how="left")
            f["rs_sector_60"] = f["ret_60"] - f["sec_ret_60"]
            f = f.drop(columns="sec_ret_60")
    # cross-sectional ranks use only same-day values
    f["xs_rank_20"] = f.groupby("date")["ret_20"].rank(pct=True)
    f["xs_rank_60"] = f.groupby("date")["ret_60"].rank(pct=True)
    from ce.features.relative import add_relative
    f = add_relative(f)
    if event_features:
        from ce.features.events import add_event_features
        f = add_event_features(f, results_calendar, event_window, results_window)
    if sector_features:
        from ce.features.sector import add_sector_features
        f = add_sector_features(f, prices, meta, **(sector_opts or {}))
    if breadth_features:
        from ce.features.sector import add_breadth_features
        f = add_breadth_features(f, prices, **(breadth_opts or {}))
    return f.sort_values(["symbol", "date"]).reset_index(drop=True)
