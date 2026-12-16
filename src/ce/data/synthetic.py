"""Synthetic NSE-like market, used for tests and for the leakage canary.

Two modes:
* ``null``: prices are unpredictable (GARCH volatility, fat tails, sector and market factors, but zero expected-return
  signal). Any model that shows an edge here is leaking future data. This is the most important test in the repo.
* ``planted``: a weak, known momentum effect is added. The pipeline must find *some* edge here, proving it can detect
  a real effect when one exists (positive control).

The raw output is deliberately messy like bhavcopy: unadjusted splits/bonuses, a few delistings, a few missing days,
so the cleaning and point-in-time universe code is exercised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["BANK", "IT", "ENERGY", "FMCG", "AUTO", "PHARMA", "METAL", "FIN", "INFRA", "CONSUMER"]


def trading_calendar(start: str = "2010-01-04", end: str = "2026-12-14", seed: int = 1) -> pd.DatetimeIndex:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    # drop ~14 exchange holidays a year at random (fixed by seed)
    mask = rng.random(len(days)) > 14 / 252
    return days[mask]


def _garch_vol(rng, n, omega, alpha, beta, base):
    var = np.empty(n)
    eps = rng.standard_t(5, size=n) / np.sqrt(5 / 3)
    v = base**2
    out = np.empty(n)
    for i in range(n):
        var[i] = v
        out[i] = np.sqrt(v) * eps[i]
        v = omega + alpha * out[i] ** 2 + beta * v
    return out, np.sqrt(var)


def make_market(n_stocks: int = 120, mode: str = "null", seed: int = 7, start: str = "2010-01-04",
                end: str = "2026-12-14", momentum_strength: float = 0.06,
                drift: float = 0.0003) -> dict[str, pd.DataFrame]:
    """Return dict with 'prices' (long raw OHLCV, unadjusted), 'corp_actions', 'index', 'macro', 'meta'."""
    assert mode in {"null", "planted"}
    rng = np.random.default_rng(seed)
    dates = trading_calendar(start, end, seed)
    T = len(dates)

    d_base = 0.011
    mkt, mkt_sig = _garch_vol(rng, T, omega=d_base**2 * 0.05, alpha=0.08, beta=0.87, base=d_base)
    mkt = mkt + drift  # default ~7.5%/yr equity drift; tests use 0 for the leakage canary
    sect = {s: _garch_vol(rng, T, omega=(0.007**2) * 0.05, alpha=0.07, beta=0.88, base=0.007)[0] for s in SECTORS}

    rows, actions, meta = [], [], []
    for i in range(n_stocks):
        sym = f"STK{i:03d}"
        sector = SECTORS[i % len(SECTORS)]
        beta = rng.uniform(0.6, 1.4)
        idio, _ = _garch_vol(rng, T, omega=(0.012**2) * 0.06, alpha=0.07, beta=0.87, base=rng.uniform(0.009, 0.02))
        r = beta * mkt + 0.8 * sect[sector] + idio
        if mode == "planted":
            # weak time-series momentum: tomorrow's drift leans on the sign of the last 60-day return
            cum = np.concatenate([[0.0], np.cumsum(r)])
            mom = np.zeros(T)
            mom[60:] = cum[60:T] - cum[: T - 60]
            r = r + momentum_strength * 0.01 * np.tanh(mom / 0.1)
        # listing / delisting to exercise the point-in-time universe
        first = 0 if i < 90 else int(rng.integers(200, T // 2))
        last = T if (i % 17 or T < 900) else int(rng.integers(T // 2, T - 300))  # ~7 delisted
        p0 = float(np.exp(rng.uniform(np.log(80), np.log(4000))))
        close = p0 * np.exp(np.cumsum(r))
        gap = rng.normal(0, 0.35, T) * np.abs(r) + 0.15 * r
        open_ = np.empty(T)
        open_[0] = p0
        open_[1:] = close[:-1] * np.exp(gap[1:])
        rng_hi = np.abs(rng.normal(0, 0.006, T)) + 0.4 * np.abs(r)
        rng_lo = np.abs(rng.normal(0, 0.006, T)) + 0.4 * np.abs(r)
        high = np.maximum(open_, close) * np.exp(rng_hi)
        low = np.minimum(open_, close) * np.exp(-rng_lo)
        size = rng.uniform(0.5, 3.0)
        vol = np.exp(rng.normal(13 + size, 0.4, T) + 8 * np.abs(r))
        deliv = np.clip(rng.normal(0.45, 0.12, T), 0.05, 0.95)
        df = pd.DataFrame({"date": dates, "symbol": sym, "open": open_, "high": high, "low": low,
                           "close": close, "volume": vol, "delivery_pct": deliv})
        df = df.iloc[first:last].copy()
        # a few random missing days (data gaps)
        drop = rng.random(len(df)) < 0.002
        df = df.loc[~drop]
        # unadjusted splits / bonuses on ~10% of names
        if i % 10 == 3 and len(df) > 600:
            k = int(rng.integers(300, len(df) - 300))
            ratio = float(rng.choice([2.0, 5.0, 10.0]))
            ex = df["date"].iloc[k]
            cols = ["open", "high", "low", "close"]
            df.loc[df["date"] >= ex, cols] = df.loc[df["date"] >= ex, cols] / ratio
            df.loc[df["date"] >= ex, "volume"] *= ratio
            actions.append({"symbol": sym, "ex_date": ex, "ratio": ratio, "kind": "split"})
        rows.append(df)
        meta.append({"symbol": sym, "sector": sector, "beta": beta})

    prices = pd.concat(rows, ignore_index=True)
    prices["traded_value"] = prices["close"] * prices["volume"]
    idx_close = 10000 * np.exp(np.cumsum(mkt))
    index = pd.DataFrame({"date": dates, "close": idx_close,
                          "open": np.r_[10000, idx_close[:-1]] * np.exp(rng.normal(0, 0.002, T))})
    vix = 100 * np.sqrt(252) * pd.Series(mkt_sig) * np.exp(rng.normal(0, 0.05, T))
    macro = pd.DataFrame({"date": dates, "vix": vix.values,
                          "usdinr": 45 * np.exp(np.cumsum(rng.normal(0.0001, 0.003, T))),
                          "crude": 80 * np.exp(np.cumsum(rng.normal(0, 0.02, T)))})
    sector_idx = {}
    for s in SECTORS:
        sector_idx[s] = 1000 * np.exp(np.cumsum(mkt + 0.8 * sect[s]))
    sectors = pd.DataFrame({"date": dates, **sector_idx})
    return {"prices": prices, "corp_actions": pd.DataFrame(actions), "index": index, "macro": macro,
            "sectors": sectors, "meta": pd.DataFrame(meta)}
