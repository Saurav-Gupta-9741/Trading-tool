"""Price-only equity factors from published research (used by the ranked portfolio's ``rank_blend`` and, behind the
``factor_features`` setting, by the model).

- ``vol_60`` / ``vol_250``: standard deviation of daily log returns over 60 / 250 bars (low-volatility anomaly:
  Ang, Hodrick, Xing and Zhang 2006; Blitz and van Vliet 2007; Indian evidence in Agarwalla, Jacob and Varma 2014).
- ``beta_250``: slope of the stock's daily log return on the index's over 250 bars (betting against beta: Frazzini and
  Pedersen 2014).
- ``amihud_250``: mean of |daily return| / traded value over 250 bars (illiquidity premium: Amihud 2002).
- ``resmom_12_1``: 12-1 momentum of returns net of the market (residual momentum: Blitz, Huij and Martens 2011): the
  daily residuals r - beta * r_index over bars t-270 .. t-21, with beta estimated over the same 250 bars (ending at
  t-21), as their mean over their standard deviation times sqrt(count) (a t-statistic).
- ``id_12_1``: information discreteness over the 12-1 momentum window (frog in the pan: Da, Gurun and Warachka 2014):
  sign(PRET) x (share of down days - share of up days) over the daily returns of bars t-251 .. t-21 (the same 231
  returns that make ``mom_12_1``). Low = the trend came in many small steps (continuous), which the paper finds
  continues; high = a few big jumps. Used with a "-" sign in ``rank_blend``.
- short-term reversal (``ret_20``) and 52-week-high proximity (``dist_hi252``, George and Hwang 2004) are already
  stock features.

Every value at date t uses only bars up to and including the close of t; windows restart at each stock's first bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ce.features.xsrank import StockBlocks

FACTOR_COLS = ["vol_60", "vol_250", "beta_250", "amihud_250", "resmom_12_1", "id_12_1"]


def price_factors(prices: pd.DataFrame, index: pd.DataFrame | pd.Series | None = None, long: int = 250,
                  short: int = 60, skip: int = 21, min_frac: float = 0.8) -> pd.DataFrame:
    """Factor columns for every (symbol, date) in ``prices`` (columns symbol, date, close and, for Amihud,
    traded_value or volume). ``index``: closes by date (frame with date/close or a Series) for beta and residual
    momentum; without it those two are NaN. A window needs ``min_frac`` of its bars to give a value."""
    p = prices[[c for c in ("symbol", "date", "close", "traded_value", "volume") if c in prices]].copy()
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values(["symbol", "date"]).reset_index(drop=True)
    b = StockBlocks(p["symbol"])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = b.diff(np.log(p["close"].to_numpy(float)), 1)
        mp_l, mp_s = max(2, int(long * min_frac)), max(2, int(short * min_frac))
        out = {"symbol": p["symbol"].to_numpy(), "date": p["date"].to_numpy()}
        out["vol_60"] = b.rolling(r, short, mp_s).std().to_numpy()
        out["vol_250"] = b.rolling(r, long, mp_l).std().to_numpy()
        tv = (p["traded_value"].to_numpy(float) if "traded_value" in p
              else p["close"].to_numpy(float) * p.get("volume", pd.Series(np.nan, index=p.index)).to_numpy(float))
        illiq = np.where(np.isfinite(tv) & (tv > 0), np.abs(r) / tv, np.nan)
        out["amihud_250"] = b.rolling(illiq, long, mp_l).mean().to_numpy()
        # frog in the pan: the 12-1 window's returns (bars t-251+1 .. t-21 as returns, like mom_12_1)
        w = 252 - skip
        mp_w = max(2, int(w * min_frac))
        fin = np.isfinite(r)
        up_, dn_ = np.where(fin, (r > 0).astype(float), np.nan), np.where(fin, (r < 0).astype(float), np.nan)
        lag = lambda x: b.shift(x, skip)
        pret = lag(b.rolling(r, w, mp_w).sum().to_numpy())
        out["id_12_1"] = np.sign(pret) * (lag(b.rolling(dn_, w, mp_w).mean().to_numpy())
                                          - lag(b.rolling(up_, w, mp_w).mean().to_numpy()))
        beta = np.full(len(p), np.nan)
        resmom = np.full(len(p), np.nan)
        if index is not None:
            ix = index.set_index("date")["close"] if isinstance(index, pd.DataFrame) else index
            ix = ix.copy()
            ix.index = pd.to_datetime(ix.index)
            ix = ix.sort_index()
            ix = ix[~ix.index.duplicated(keep="last")]
            m_by_date = np.log(ix.astype(float)).diff()
            m = m_by_date.reindex(p["date"]).to_numpy(float)
            ok = np.isfinite(r) & np.isfinite(m)
            rr, mm = np.where(ok, r, np.nan), np.where(ok, m, np.nan)
            mean = lambda x: b.rolling(x, long, mp_l).mean().to_numpy()
            cov = mean(rr * mm) - mean(rr) * mean(mm)
            var = mean(mm * mm) - mean(mm) ** 2
            beta = np.where(var > 0, cov / var, np.nan)
            # residual momentum: beta known at t-skip applied to the daily returns from t-long-skip+1 .. t-skip
            b_lag = b.shift(beta, skip)
            # residual of each bar s with the beta of t-skip: sum_s (r_s - B m_s) = S_r - B S_m and
            # sum_s (r_s - B m_s)^2 = S_rr - 2 B S_rm + B^2 S_mm, sums over the window ending at t-skip
            ssum = lambda x: b.shift(b.rolling(x, long, mp_l).sum().to_numpy(), skip)
            cnt = b.shift(b.rolling(np.where(ok, 1.0, np.nan), long, mp_l).count().to_numpy(), skip)
            s_r, s_m = ssum(rr), ssum(mm)
            s_rr, s_rm, s_mm = ssum(rr * rr), ssum(rr * mm), ssum(mm * mm)
            e_sum = s_r - b_lag * s_m
            e_sq = s_rr - 2 * b_lag * s_rm + b_lag ** 2 * s_mm
            e_var = (e_sq - e_sum ** 2 / cnt) / (cnt - 1)
            resmom = np.where(e_var > 0, e_sum / np.sqrt(np.where(e_var > 0, e_var, np.nan) * cnt), np.nan)
        out["beta_250"] = beta
        out["resmom_12_1"] = resmom
    return pd.DataFrame(out)


def add_price_factors(rows: pd.DataFrame, prices: pd.DataFrame, index=None, cols: list[str] | None = None,
                      **kw) -> pd.DataFrame:
    """``rows`` with the factor columns (``cols``, default all, skipping those already present) joined on
    (symbol, date). Rows whose stock or date is not in ``prices`` get NaN."""
    want = [c for c in (cols or FACTOR_COLS) if c in FACTOR_COLS and c not in rows]
    if not want:
        return rows
    syms = set(rows["symbol"].unique())
    f = price_factors(prices[prices["symbol"].isin(syms)], index, **kw)[["symbol", "date"] + want]
    key = rows[["symbol", "date"]].assign(date=pd.to_datetime(rows["date"]))
    vals = key.merge(f, on=["symbol", "date"], how="left")
    out = rows.copy(deep=False)
    for c in want:
        out[c] = vals[c].to_numpy()
    return out
