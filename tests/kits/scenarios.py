"""Builders for tricky-market test kits.

Everything here starts from the generic synthetic market (``ce.data.synthetic.make_market``) or from a hand-made
single-symbol bar series, then applies one named stress (crash, halt, split, bad tick, ...). Nothing is tuned to make a
particular test pass: each helper describes a market event in plain terms (how far, how many days, which symbol).
"""
from __future__ import annotations

import copy
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd

from ce.config import SETTINGS
from ce.data.clean import clean_prices
from ce.data.synthetic import make_market

# small universe so a 25-stock market behaves like the real top-100 setup
KIT_SETTINGS = replace(SETTINGS, universe_size=10, liquidity_window=60, min_history=120)
OHLC = ["open", "high", "low", "close"]


# ---------------------------------------------------------------- single-symbol bars (label kits)
def bars(close, open_=None, high=None, low=None, symbol: str = "X", start: str = "2021-01-04",
         volume: float = 1e6) -> pd.DataFrame:
    """One symbol's daily bars. Missing open/high/low default to close (high/low widened to cover open)."""
    c = np.asarray(close, float)
    o = c.copy() if open_ is None else np.asarray(open_, float)
    h = np.maximum(o, c) if high is None else np.asarray(high, float)
    lo = np.minimum(o, c) if low is None else np.asarray(low, float)
    d = pd.bdate_range(start, periods=len(c))
    return pd.DataFrame({"date": d, "symbol": symbol, "open": o, "high": h, "low": lo, "close": c,
                         "volume": volume, "traded_value": c * volume})


def flat_bars(n: int, price: float = 100.0, half_range: float = 0.5, **kw) -> pd.DataFrame:
    """Quiet stock: open = close = price, range +- half_range."""
    c = np.full(n, price)
    return bars(c, c, c + half_range, c - half_range, **kw)


# ---------------------------------------------------------------- synthetic market (pipeline kits)
@lru_cache(maxsize=4)
def _raw(n_stocks: int, seed: int, start: str, end: str) -> dict:
    return make_market(n_stocks=n_stocks, mode="null", seed=seed, start=start, end=end, drift=0.0)


def raw_market(n_stocks: int = 25, seed: int = 11, start: str = "2015-01-01", end: str = "2018-06-29") -> dict:
    """Raw (unadjusted) synthetic market. A deep copy, so callers may mutate it."""
    return copy.deepcopy(_raw(n_stocks, seed, start, end))


def clean(m: dict, actions: pd.DataFrame | None = None) -> dict:
    """Same cleaning as ``build_synthetic``: back-adjust corporate actions, sort. Uses the market's own action file
    unless ``actions`` is given."""
    m = dict(m)
    acts = m.get("corp_actions") if actions is None else actions
    m["prices"], m["corp_actions"], _ = clean_prices(m["prices"], acts)
    return m


def market_dates(m: dict) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(m["prices"]["date"].unique()))


def symbol_rows(m: dict, sym: str) -> pd.DataFrame:
    p = m["prices"]
    return p[p["symbol"] == sym].sort_values("date")


def _retv(p: pd.DataFrame) -> pd.DataFrame:
    p["traded_value"] = p["close"] * p["volume"]
    return p


def inject_crash(m: dict, start: pd.Timestamp, days: int = 15, total: float = 0.35, gap_share: float = 0.6,
                 vix_mult: float = 3.0, volume_mult: float = 2.0) -> dict:
    """Market-wide fall of ``total`` spread evenly over ``days`` trading days from ``start``.

    On each crash day ``gap_share`` of that day's fall happens overnight (gap-down open), the rest intraday. Prices
    after the crash stay at the lower level. India VIX jumps ``vix_mult`` times during the crash and decays after;
    volume rises ``volume_mult`` times on crash days. Nothing before ``start`` changes.
    """
    m = copy.deepcopy(m)
    dates = market_dates(m)
    i0 = dates.searchsorted(start)
    d = np.zeros(len(dates))
    d[i0:i0 + days] = np.log(1 - total) / days
    F = pd.Series(np.exp(np.cumsum(d)), index=dates)
    Fprev = F.shift(1).fillna(1.0)
    dd = pd.Series(d, index=dates)

    p = m["prices"]
    f, fp, dr = (x.reindex(p["date"]).to_numpy() for x in (F, Fprev, dd))
    o_scale = fp * np.exp(gap_share * dr)
    p["open"] = p["open"] * o_scale
    for c in ("high", "low", "close"):
        p[c] = p[c] * f
    p["high"] = p[["open", "high", "close"]].max(axis=1)
    p["low"] = p[["open", "low", "close"]].min(axis=1)
    p.loc[dr < 0, "volume"] *= volume_mult
    m["prices"] = _retv(p)

    ix = m["index"]
    fi, fpi, dri = (x.reindex(ix["date"]).to_numpy() for x in (F, Fprev, dd))
    ix["close"] = ix["close"] * fi
    ix["open"] = ix["open"] * fpi * np.exp(gap_share * dri)
    if "sectors" in m:
        sec = m["sectors"]
        fs = F.reindex(sec["date"]).to_numpy()
        for c in sec.columns.drop("date"):
            sec[c] = sec[c] * fs
    if "macro" in m:
        mac = m["macro"]
        k = dates.get_indexer(pd.DatetimeIndex(mac["date"])) - i0
        w = np.where(k < 0, 0.0, np.where(k < days, 1.0, np.exp(-(k - days) / 10.0)))
        mac["vix"] = mac["vix"] * (1 + (vix_mult - 1) * w)
    return m


def collapse_and_delist(m: dict, sym: str, last: pd.Timestamp, days: int = 10, total: float = 0.6) -> dict:
    """``sym`` falls ``total`` over the ``days`` trading days ending at ``last`` and then never trades again."""
    m = copy.deepcopy(m)
    p = m["prices"]
    mine = p["symbol"] == sym
    sd = pd.DatetimeIndex(p.loc[mine, "date"].sort_values())
    j = sd.searchsorted(last)
    step = np.log(1 - total) / days
    for k, dt in enumerate(sd[j - days + 1: j + 1]):
        rows = mine & (p["date"] >= dt)
        p.loc[rows, OHLC] = p.loc[rows, OHLC] * np.exp(step)
    m["prices"] = p[~(mine & (p["date"] > sd[j]))].reset_index(drop=True)
    return m


def halt(m: dict, sym: str, first: pd.Timestamp, n_days: int) -> dict:
    """``sym`` does not trade for ``n_days`` consecutive market days from ``first`` (rows removed); the price keeps
    its underlying path, so the reopening gap is whatever the market did meanwhile."""
    m = copy.deepcopy(m)
    p = m["prices"]
    dates = market_dates(m)
    i = dates.searchsorted(first)
    gone = set(dates[i:i + n_days])
    m["prices"] = p[~((p["symbol"] == sym) & p["date"].isin(gone))].reset_index(drop=True)
    return m


def freeze(m: dict, sym: str, first: pd.Timestamp, n_days: int, daily_move: float = 0.0) -> dict:
    """Circuit-locked: for ``n_days`` from ``first`` the stock prints open = high = low = close, moving by
    ``daily_move`` (log) each day from the prior close (0 = completely flat). Later prices are shifted to stay
    continuous with the frozen level."""
    m = copy.deepcopy(m)
    p = m["prices"]
    mine = np.flatnonzero((p["symbol"] == sym).to_numpy())
    mine = mine[np.argsort(p["date"].to_numpy()[mine])]
    d = p["date"].to_numpy()[mine]
    j = int(np.searchsorted(d, np.datetime64(first)))
    level = float(p.at[mine[j - 1], "close"])
    for k in range(n_days):
        level *= np.exp(daily_move)
        p.loc[mine[j + k], OHLC] = level
    after = mine[j + n_days:]
    if len(after):
        ratio = level / float(p.at[after[0], "open"])
        p.loc[after, OHLC] = p.loc[after, OHLC] * ratio
    m["prices"] = _retv(p)
    return m


def bad_tick(m: dict, sym: str, day: pd.Timestamp, mult: float = 10.0) -> dict:
    """One-day misprint: every price on ``day`` is ``mult`` times the true value, back to normal next day."""
    m = copy.deepcopy(m)
    p = m["prices"]
    r = (p["symbol"] == sym) & (p["date"] == day)
    assert r.sum() == 1
    p.loc[r, OHLC] = p.loc[r, OHLC] * mult
    m["prices"] = _retv(p)
    return m


def unadjusted_split(m: dict, sym: str, ex_date: pd.Timestamp, ratio: float) -> tuple[dict, pd.DataFrame]:
    """Raw bhavcopy view of a split: prices from ex_date on divided by ``ratio``, volume multiplied. Returns the
    market and the matching corporate-action record."""
    m = copy.deepcopy(m)
    p = m["prices"]
    r = (p["symbol"] == sym) & (p["date"] >= ex_date)
    p.loc[r, OHLC] = p.loc[r, OHLC] / ratio
    p.loc[r, "volume"] = p.loc[r, "volume"] * ratio
    m["prices"] = _retv(p)
    rec = pd.DataFrame({"symbol": [sym], "ex_date": [pd.Timestamp(ex_date)], "ratio": [ratio], "kind": ["split"]})
    return m, rec


def overnight_gaps(prices: pd.DataFrame, sym: str) -> pd.Series:
    g = prices[prices["symbol"] == sym].sort_values("date")
    return pd.Series(np.log(g["open"].to_numpy() / g["close"].shift(1).to_numpy()), index=g["date"].to_numpy())


def numeric_inf_cols(df: pd.DataFrame) -> list[str]:
    num = df.select_dtypes(include=[np.number])
    return [c for c in num.columns if np.isinf(num[c].to_numpy(float)).any()]
