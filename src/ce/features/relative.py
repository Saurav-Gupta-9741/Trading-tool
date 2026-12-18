"""Market-relative features and training target (settings ``xs_features`` and ``train_target``).

Why: published work finds that short-term moves reverse and 3-12 month moves continue, and that both effects are
cleaner on returns net of the market (residual returns) and on ranks within each day. Absolute features and an
absolute target let the model mostly time the market (every stock's odds move together with the index and VIX), which
can flip sign out of sample. Ranks within a date remove that. All inputs are known at the close of day t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# features ranked within each date (0..1); the model learns the sign, nothing is assumed
RANKED = ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "vol_20", "vol_ratio", "atr_pct", "rsi_14", "dist_ma50",
          "dist_ma200", "dist_hi252", "volume_z", "deliv_z", "gap_1"]
EXTRA = ["res_1", "res_5", "mom_12_1", "mom_12_1_rank", "res_1_rank", "res_5_rank"]
XS_FEATURES = [f"{c}_xr" for c in RANKED] + EXTRA


def add_relative(df: pd.DataFrame, ranker=None) -> pd.DataFrame:
    """Add residual (net-of-index) reversal, 12-1 momentum and within-date ranks. Needs columns date, symbol, close,
    ret_1, ret_5 and idx_ret_1, idx_ret_5 (if the index ones are missing, the residual equals the raw return).
    ``ranker``: a ``DateRanker`` already built on ``df["date"]`` (built here if None)."""
    df = df.copy(deep=False)     # copy-on-write: new columns never reach the caller's frame
    for k in (1, 5):
        idx = df[f"idx_ret_{k}"] if f"idx_ret_{k}" in df else 0.0
        df[f"res_{k}"] = df[f"ret_{k}"] - idx
    lc = np.log(df["close"].astype(float))
    g = lc.groupby(df["symbol"])
    df["mom_12_1"] = g.shift(21) - g.shift(252)   # 12-month return skipping the latest month
    from ce.features.xsrank import DateRanker
    ranker = DateRanker(df["date"]) if ranker is None else ranker
    by = df.groupby("date") if not ranker.ok else None

    def rank(c):
        if by is None and (pd.api.types.is_float_dtype(df[c].dtype) or pd.api.types.is_integer_dtype(df[c].dtype)):
            return ranker.rank_series(df[c])
        return (by if by is not None else df.groupby("date"))[c].rank(pct=True)

    new = {}
    for c in RANKED:
        if c in df:
            new[f"{c}_xr"] = rank(c)
    for c in ("mom_12_1", "res_1", "res_5"):
        new[f"{c}_rank"] = rank(c)
    for k, v in new.items():
        df[k] = v
    return df


def feature_cols(base: list[str], df: pd.DataFrame, s) -> list[str]:
    cols = [c for c in base if c in df.columns]
    if not getattr(s, "static_sector_feature", False):
        # rs_sector_60 comes from a sector map of TODAY's index members: whether a stock has a value at all tells the
        # model it later made the index (India: +1.7 pts of 20-day return), so it is a look-ahead and stays out.
        cols = [c for c in cols if c != "rs_sector_60"]
    if getattr(s, "xs_features", False):
        cols += [c for c in XS_FEATURES if c in df.columns and c not in cols]
    if getattr(s, "event_features", False):
        from ce.features.events import EVENT_FEATURES
        cols += [c for c in EVENT_FEATURES if c in df.columns and c not in cols and df[c].notna().any()]
    if getattr(s, "sector_features", False) or getattr(s, "breadth_features", False):
        from ce.features.sector import breadth_feature_names, sector_feature_names
        extra = []
        if getattr(s, "sector_features", False):
            extra += sector_feature_names(s.sector_windows)
        if getattr(s, "breadth_features", False):
            extra += breadth_feature_names(s.breadth_ma)
        cols += [c for c in extra if c in df.columns and c not in cols and df[c].notna().any()]
    return cols


def sector_opts(s) -> dict:
    return dict(windows=tuple(s.sector_windows), peer_source=s.peer_source, peer_k=s.peer_k,
                peer_lookback=s.peer_lookback, peer_every=s.peer_every, peer_pool=s.peer_pool,
                liquidity_window=s.liquidity_window, min_group=s.peer_min_group)


def breadth_opts(s) -> dict:
    return dict(mas=tuple(s.breadth_ma), ad_window=s.breadth_ad_window, disp_window=s.breadth_disp_window,
                pool=s.breadth_pool, liquidity_window=s.liquidity_window)


def train_target(df: pd.DataFrame, s) -> pd.Series:
    """What the primary model learns. 'barrier' = hit the +ATR target before the stop (the trading label).
    'relative' = the stock's forward return beat the day's median across the universe (a market-neutral ranking
    target). 'xs_rank' = the stock's within-day percentile rank (0..1) of its volatility-normalised forward return,
    see ``xs_rank_target``; a regression target (NaN where the forward return or ATR is missing). The odds shown are
    still calibrated to the barrier label afterwards."""
    tt = getattr(s, "train_target", "barrier")
    if tt == "xs_rank":
        return xs_rank_target(df, getattr(s, "horizon", 20))
    if tt == "relative" and "fwd_ret" in df:
        r = df.groupby("date")["fwd_ret"].rank(pct=True)
        y = (r > 0.5).astype(float)
        return y.where(r.notna(), df["label"]).astype(int)
    return df["label"].astype(int)


def is_regression(s) -> bool:
    """True when the primary model is a regressor (continuous target) rather than the barrier classifier."""
    return getattr(s, "train_target", "barrier") == "xs_rank"


def xs_rank_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Cross-sectional, volatility-normalised target: fwd_ret / (atr_pct x sqrt(horizon)), ranked within each date
    (pct, 0..1]. The day's common move drops out (same rank whatever the market did), and dividing by the stock's own
    ATR% (known at the close of t) stops the ranking from rewarding sheer volatility. fwd_ret is the log return from
    the open of t+1 to the close of t+horizon: future prices are used only as the target, and the purge (label_end =
    t+horizon) covers that window."""
    z = df["fwd_ret"] / (df["atr_pct"].where(df["atr_pct"] > 0) * np.sqrt(max(int(horizon), 1)))
    return z.groupby(df["date"]).rank(pct=True)


def fit_primary(X: pd.DataFrame, df: pd.DataFrame, s, seed: int = 7):
    """Fit the primary model on ``train_target`` (classifier for the barrier/relative labels, regressor for
    xs_rank, trained only on rows whose target is known). ``lgbm.predict`` handles both."""
    from ce.models import lgbm

    y = train_target(df, s)
    if is_regression(s):
        ok = y.notna().to_numpy()
        return lgbm.fit_regressor(X[ok], y[ok], seed)
    return lgbm.fit(X, y, seed)
