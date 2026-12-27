"""Monthly cross-sectional ranking model (an option, see reports/monthly_rank_plan.md).

Instead of asking "will this stock go up 2 ATR before it falls 1 ATR in 20 days" (a coin flip, AUC 0.51-0.53), it asks
"which stocks in today's universe will do better than the others over the next month". Research only, paper only.

- Target: ``fwd`` = return from the open of t+1 to the open of t+1+horizon (21 trading days), turned into its
  percentile rank within the day's universe (= the return in excess of the cross-sectional median, as a rank).
- Features: published price factors (12-1 momentum, frog in the pan, residual momentum, 1-month reversal, 60/250-day
  volatility, beta, Amihud illiquidity, 52-week-high distance) and the stock technicals, each as its percentile rank
  within the day's universe. Everything is known at the close of t.
- Model: a small LightGBM regressor on the rank target, fitted walk-forward (expanding window, purge on each row's
  outcome end, embargo of at least the horizon). The locked holdout is never built into research rows.
- Book: ``book`` runs the existing ranked engine monthly (top decile, buffer, next-open trades, costs on turnover).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from ce.backtest.walkforward import assert_no_holdout, effective_embargo, holdout_start, research_mask, walk_forward
from ce.features.xsrank import StockBlocks

FACTORS = ["mom_12_1", "id_12_1", "resmom_12_1", "ret_20", "vol_60", "vol_250", "beta_250", "amihud_250",
           "dist_hi252"]
TECH = ["ret_1", "ret_5", "ret_60", "ret_120", "vol_20", "vol_ratio", "atr_pct", "rsi_14", "dist_ma50", "dist_ma200",
        "volume_z", "deliv_z", "gap_1"]
FEATURES = FACTORS + TECH
X_COLS = [f"{c}_r" for c in FEATURES]
# SEC fundamentals (ce.data.sec_fundamentals, US only, point in time; reports/sec_fund_plan.md). Option, off by default.
FUND = ["bm", "ep", "gpa", "ag", "acc"]
X_COLS_FUND = X_COLS + [f"{c}_r" for c in FUND]
HORIZON = 21
SAMPLE_EVERY = 5
PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=500, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)


def forward_open_return(prices: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """(symbol, date, fwd, label_end): ``fwd`` = open[t+1+horizon] / open[t+1] - 1 by the stock's own bars;
    ``label_end`` = the date of bar t+1+horizon (so a row is never treated as resolved before its outcome is known).

    A stock that stopped trading (delisted, merged) while the market traded on for more than a full window past its
    last bar has its open windows closed at its last close, as the barrier labels and the ranked book do, so its last
    month (often a collapse) is not silently dropped from the target; their ``label_end`` is the market day on which
    that end became known. A stock still trading at the end of the data gets NaN there (unresolved), and so does any
    row with no next open to buy at. Without a ``close`` column ended stocks get NaN too."""
    cols = ["symbol", "date", "open"] + (["close"] if "close" in prices else [])
    p = prices[cols].copy()
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values(["symbol", "date"]).reset_index(drop=True)
    b = StockBlocks(p["symbol"])
    o = p["open"].to_numpy(float)
    dates = p["date"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd = b.shift(o, -(1 + horizon)) / b.shift(o, -1) - 1
    end_pos = b.group_start + np.minimum(b.pos + 1 + horizon, b.size - 1)
    label_end = dates[end_pos]
    if "close" in p and len(p):
        tdays = np.unique(dates)
        last_pos = b.group_start + b.size - 1
        last_day = dates[last_pos]
        ended = (len(tdays) > horizon + 1) & (last_day < tdays[max(len(tdays) - horizon - 2, 0)])
        tail = ended & (b.pos + 1 + horizon >= b.size) & (b.pos + 1 < b.size)
        if tail.any():
            c = p["close"].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                fwd = np.where(tail, c[last_pos] / b.shift(o, -1) - 1, fwd)
            known = tdays[np.minimum(np.searchsorted(tdays, last_day) + horizon + 1, len(tdays) - 1)]
            label_end = np.where(tail, np.maximum(label_end, known), label_end)
    return pd.DataFrame({"symbol": p["symbol"].to_numpy(), "date": dates, "fwd": fwd, "label_end": label_end})


def build_panel(data: dict, s, members: pd.DataFrame | None = None, horizon: int = HORIZON) -> pd.DataFrame:
    """One row per (date, symbol) inside the point-in-time universe, with raw features, within-date ranked features
    (``*_r``), ``fwd``, ``label_end`` and the training target ``y`` (within-date percentile of ``fwd``)."""
    from ce.data.clean import point_in_time_universe
    from ce.features.factors import add_price_factors
    from ce.features.technical import build_features

    prices = data["prices"].assign(date=lambda x: pd.to_datetime(x["date"]))
    uni = point_in_time_universe(prices, s.universe_size, s.liquidity_window, s.min_history, members=members)
    uni = uni[uni["in_universe"].fillna(False).astype(bool)][["date", "symbol"]]
    px = prices[prices["symbol"].isin(set(uni["symbol"]))]
    feats = build_features(px, data["index"], data.get("macro"), atr_window=s.atr_window)
    feats = feats.merge(uni, on=["date", "symbol"], how="inner")
    feats = add_price_factors(feats, px, data.get("index"))
    keep = ["date", "symbol"] + [c for c in FEATURES if c in feats]
    df = feats[keep].merge(forward_open_return(px, horizon), on=["symbol", "date"], how="left")
    for c in FEATURES:
        if c not in df:
            df[c] = np.nan
    g = df.groupby("date")
    for c in FEATURES:
        df[f"{c}_r"] = g[c].rank(pct=True)
    df["y"] = g["fwd"].rank(pct=True)
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def add_fundamentals(panel: pd.DataFrame, snaps: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """``panel`` with the five SEC factors (raw and within-date ranked ``*_r``), each from the last filing strictly
    before the row's date (``ce.data.sec_fundamentals.point_in_time``)."""
    from ce.data.sec_fundamentals import point_in_time
    df = panel.drop(columns=[c for c in FUND + [f"{c}_r" for c in FUND] if c in panel]).reset_index(drop=True)
    f = point_in_time(df, snaps, prices)
    for c in FUND:
        df[c] = f[c].to_numpy()
    g = df.groupby("date")
    for c in FUND:
        df[f"{c}_r"] = g[c].rank(pct=True)
    return df


def fit_lgbm(X: pd.DataFrame, y: pd.Series, seed: int = 7):
    import lightgbm as lgb

    from ce.models.lgbm import threads
    return lgb.LGBMRegressor(**PARAMS, n_jobs=threads(), random_state=seed).fit(X, y)


@dataclass
class FoldInfo:
    k: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int
    train_last_date: pd.Timestamp
    train_last_label_end: pd.Timestamp
    embargo_cut: pd.Timestamp


def walk_forward_scores(panel: pd.DataFrame, trading_days, s, fit: Callable | None = None,
                        horizon: int = HORIZON, sample_every: int = SAMPLE_EVERY,
                        x_cols: list | None = None) -> tuple[pd.DataFrame, list]:
    """Out-of-sample ``score`` for every research row in a test block. ``trading_days``: the full price calendar
    (holdout included: it only fixes where the holdout starts). ``fit(X, y)`` returns an object with ``predict``
    (default: the small LightGBM). Training rows: outcome window ended before the test block (purge), decision date
    at least ``max(embargo_days, horizon)`` trading days before it (embargo), every ``sample_every``-th trading day.
    ``x_cols``: model inputs (default X_COLS; X_COLS_FUND adds the SEC fundamentals)."""
    fit = fit or fit_lgbm
    x_cols = list(x_cols or X_COLS)
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_days)).unique()))
    h_start = holdout_start(td, s.holdout_months)
    res = panel[research_mask(panel, h_start)].reset_index(drop=True)
    emb = effective_embargo(s.embargo_days, horizon)
    folds = walk_forward(res, s.train_years_min, s.test_months, emb, td)
    sampled = set(td[::max(1, int(sample_every))])
    out, info = [], []
    for f in folds:
        tr = res.loc[f.train_idx]
        tr = tr[tr["y"].notna() & tr["date"].isin(sampled)]
        te = res.loc[f.test_idx]
        if len(tr) < 50 or te.empty:
            continue
        assert_no_holdout(tr, h_start, "monthly_rank train")
        assert_no_holdout(te, h_start, "monthly_rank test")
        m = fit(tr[x_cols], tr["y"])
        o = te[["date", "symbol", "fwd", "label_end", "mom_12_1"]].copy()
        o["score"] = np.asarray(m.predict(te[x_cols]), float)
        o["fold"] = f.k
        out.append(o)
        info.append(FoldInfo(f.k, f.test_start, f.test_end, len(tr), tr["date"].max(), tr["label_end"].max(),
                             td[max(td.searchsorted(f.test_start) - emb, 0)]))
    cols = ["date", "symbol", "fwd", "label_end", "mom_12_1", "score", "fold"]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)), info


def rank_ic(rows: pd.DataFrame, score: str, every: int = HORIZON, target: str = "fwd") -> dict:
    """Spearman rank IC of ``score`` vs ``target`` on every ``every``-th scored date (non-overlapping outcome
    windows), with its mean, t and the share of positive dates."""
    d = rows.dropna(subset=[score, target])
    dates = sorted(d["date"].unique())[::max(1, every)]
    d = d[d["date"].isin(dates)]
    ic = d.groupby("date").apply(lambda g: g[score].rank().corr(g[target].rank()) if len(g) > 5 else np.nan,
                                 include_groups=False).dropna()
    n = len(ic)
    sd = ic.std(ddof=1) if n > 1 else np.nan
    return {"mean": float(ic.mean()) if n else None, "t": float(ic.mean() / sd * np.sqrt(n)) if n > 2 and sd > 0 else None,
            "hit": float((ic > 0).mean()) if n else None, "dates": int(n)}


def book(rows: pd.DataFrame, prices: pd.DataFrame, s, score: str = "score", cost: float | None = None, index=None,
         n: int | None = None, every: int = HORIZON, buffer: float | None = None):
    """Monthly top-decile book on ``rows`` through the existing ranked engine: top ``n`` (default rank_n = 10 of 100),
    re-ranked every ``every`` trading days, kept while in the top buffer x n, next-open trades, ``cost`` round trip
    on every traded amount. No blend: the score alone ranks. Returns (equity, trades, stats incl. basket curve)."""
    from ce.backtest.ranked import simulate_ranked
    return simulate_ranked(rows, prices, s, score=score, n=n, every=every, buffer=buffer, cost=cost, index=index,
                           blend="", regime=False, weight="equal", sector_cap=0, keep_basket=True)
