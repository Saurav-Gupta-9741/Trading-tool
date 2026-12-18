"""Features. Every value at row (symbol, t) uses only data up to the close of day t.

Rolling windows look backwards only; nothing here calls shift(-k). The leakage suite checks this by recomputing features
on data truncated at t and asserting identical values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ce.features.xsrank import DateRanker, StockBlocks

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
    """Per-stock features of one stock's bars (any order; sorted by date here)."""
    g = g.sort_values("date")
    f = _stock_features_sorted(g.reset_index(drop=True), atr_window)
    f.index = g.index
    return f


def _ewm_mean(x: pd.Series, blocks: StockBlocks, n: int) -> np.ndarray:
    """``ewm(alpha=1/n, adjust=False, min_periods=n).mean()`` run stock by stock."""
    r = x.groupby(blocks.codes, sort=True).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return r.to_numpy(float)          # groups come out in block order, rows by position: the frame's own order


def _stock_features_sorted(g: pd.DataFrame, atr_window: int = 14) -> pd.DataFrame:
    """Per-stock features of a frame sorted by (symbol, date) with a default index, all stocks at once. Every
    window, shift and smoothing restarts at each stock's first row, so the numbers equal running each stock alone."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return _stock_features_body(g, atr_window)


def _stock_features_body(g: pd.DataFrame, atr_window: int) -> pd.DataFrame:
    b = StockBlocks(g["symbol"])
    close = g["close"].to_numpy(float)
    lc = np.log(close)
    r1 = b.diff(lc, 1)
    cols: dict = {"date": g["date"].values, "symbol": g["symbol"].values}
    for k in (1, 5, 20, 60, 120):
        cols[f"ret_{k}"] = r1 if k == 1 else b.diff(lc, k)
    cols["vol_20"] = b.rolling(r1, 20).std().to_numpy()
    cols["vol_ratio"] = cols["vol_20"] / b.rolling(r1, 120).std().to_numpy()
    hi, lo = g["high"].to_numpy(float), g["low"].to_numpy(float)
    pc = b.shift(close, 1)
    tr = pd.DataFrame({"a": hi - lo, "b": np.abs(hi - pc), "c": np.abs(lo - pc)}).max(axis=1).to_numpy()
    a = b.rolling(tr, atr_window).mean().to_numpy()
    cols["atr"] = a
    cols["atr_pct"] = a / close
    d = pd.Series(b.diff(close, 1))
    up = _ewm_mean(d.clip(lower=0), b, 14)
    dn = pd.Series(_ewm_mean(-d.clip(upper=0), b, 14))
    cols["rsi_14"] = (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()
    cols["dist_ma50"] = close / b.rolling(close, 50).mean().to_numpy() - 1
    cols["dist_ma200"] = close / b.rolling(close, 200).mean().to_numpy() - 1
    cols["dist_hi252"] = close / b.rolling(hi, 252).max().to_numpy() - 1
    lv = np.log(g["volume"].clip(lower=1)).to_numpy(float)
    cols["volume_z"] = (lv - b.rolling(lv, 60).mean().to_numpy()) / b.rolling(lv, 60).std().to_numpy()
    if "delivery_pct" in g:
        # a stock with no delivery data at all gets NaN, as do the first 59 rows of any stock (60-row window)
        dv = g["delivery_pct"].to_numpy(float)
        cols["deliv_z"] = (dv - b.rolling(dv, 60).mean().to_numpy()) / b.rolling(dv, 60).std().to_numpy()
    else:
        cols["deliv_z"] = np.full(len(g), np.nan)
    cols["gap_1"] = np.log(g["open"].to_numpy(float) / pc)
    cols["close"] = g["close"].values
    return pd.DataFrame(cols, index=g.index)


def build_features(prices: pd.DataFrame, index: pd.DataFrame, macro: pd.DataFrame | None = None,
                   sectors: pd.DataFrame | None = None, meta: pd.DataFrame | None = None,
                   atr_window: int = 14, event_features: bool = False,
                   results_calendar: pd.DataFrame | None = None, event_window: int = 20,
                   results_window: int = 63, sector_features: bool = False, breadth_features: bool = False,
                   sector_opts: dict | None = None, breadth_opts: dict | None = None) -> pd.DataFrame:
    # rows sorted by (symbol, date) once: per-stock windows run over all stocks in one pass, and the frame is
    # already in the order it is returned in
    f = _stock_features_sorted(prices.sort_values(["symbol", "date"]).reset_index(drop=True), atr_window)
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
    ranker = DateRanker(f["date"])
    f["xs_rank_20"] = ranker.rank_series(f["ret_20"])
    f["xs_rank_60"] = ranker.rank_series(f["ret_60"])
    from ce.features.relative import add_relative
    f = add_relative(f, ranker)
    if event_features:
        from ce.features.events import add_event_features
        f = add_event_features(f, results_calendar, event_window, results_window)
    if sector_features:
        from ce.features.sector import add_sector_features
        f = add_sector_features(f, prices, meta, **(sector_opts or {}))
    if breadth_features:
        from ce.features.sector import add_breadth_features
        f = add_breadth_features(f, prices, **(breadth_opts or {}))
    # the rows are normally in (symbol, date) order already: sort only the two keys to check, and move the whole
    # frame only if they are not
    order = f[["symbol", "date"]].reset_index(drop=True).sort_values(["symbol", "date"]).index.to_numpy()
    f = f.reset_index(drop=True)
    return f if np.array_equal(order, np.arange(len(f))) else f.take(order).reset_index(drop=True)
