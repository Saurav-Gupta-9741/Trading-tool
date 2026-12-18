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


def add_relative(df: pd.DataFrame) -> pd.DataFrame:
    """Add residual (net-of-index) reversal, 12-1 momentum and within-date ranks. Needs columns date, symbol, close,
    ret_1, ret_5 and idx_ret_1, idx_ret_5 (if the index ones are missing, the residual equals the raw return)."""
    df = df.copy()
    for k in (1, 5):
        idx = df[f"idx_ret_{k}"] if f"idx_ret_{k}" in df else 0.0
        df[f"res_{k}"] = df[f"ret_{k}"] - idx
    lc = np.log(df["close"].astype(float))
    g = lc.groupby(df["symbol"])
    df["mom_12_1"] = g.shift(21) - g.shift(252)   # 12-month return skipping the latest month
    by = df.groupby("date")
    for c in RANKED:
        if c in df:
            df[f"{c}_xr"] = by[c].rank(pct=True)
    for c in ("mom_12_1", "res_1", "res_5"):
        df[f"{c}_rank"] = by[c].rank(pct=True)
    return df


def feature_cols(base: list[str], df: pd.DataFrame, s) -> list[str]:
    cols = [c for c in base if c in df.columns]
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
    target). The odds shown are still calibrated to the barrier label afterwards."""
    if getattr(s, "train_target", "barrier") == "relative" and "fwd_ret" in df:
        r = df.groupby("date")["fwd_ret"].rank(pct=True)
        y = (r > 0.5).astype(float)
        return y.where(r.notna(), df["label"]).astype(int)
    return df["label"].astype(int)
