"""Triple-barrier labels.

Decision at the close of day t (ATR known at t). Entry at the OPEN of day t+1. Barriers:
  upper = entry + target_atr * ATR_t,  lower = entry - stop_atr * ATR_t,  time = close of day t+horizon.
Rules for daily bars (conservative):
  * gap through a barrier at a later open exits at that open;
  * if a day's range touches both barriers, the stop is assumed hit first.
label = 1 if the upper barrier is hit first, else 0. Net return subtracts the round-trip cost.
Rows whose full horizon is not yet in the data get NaN (unresolved), never a guess. The exception is a stock that has
stopped trading (delisted, merged, renamed) while the market went on: its open trades are closed at the last price we
have, so trades into a collapse such as a delisting still count (no survivorship bias).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _one(o, h, l, c, a, horizon, up_k, dn_k, cost, ended=False):
    n = len(c)
    out = np.full((n, 6), np.nan)  # label, exit_idx_offset, entry, exit, ret_net, r_mult
    for t in range((n - 1) if ended else (n - horizon)):
        if not np.isfinite(a[t]) or a[t] <= 0:
            continue
        hz = min(horizon, n - 1 - t)
        entry = o[t + 1]
        up, dn = entry + up_k * a[t], entry - dn_k * a[t]
        lab, ex, k_hit = 0.0, np.nan, hz
        for k in range(1, hz + 1):
            j = t + k
            if k > 1 and o[j] <= dn:
                ex, k_hit = o[j], k
                break
            if k > 1 and o[j] >= up:
                lab, ex, k_hit = 1.0, o[j], k
                break
            if l[j] <= dn:
                ex, k_hit = dn, k
                break
            if h[j] >= up:
                lab, ex, k_hit = 1.0, up, k
                break
        if np.isnan(ex):
            ex = c[t + hz]
            lab = 0.0
        ret = ex / entry - 1 - cost
        r_mult = (ex - entry - cost * entry) / (dn_k * a[t])
        out[t] = (lab, k_hit, entry, ex, ret, r_mult)
    return out


def triple_barrier(prices: pd.DataFrame, atr_series: pd.Series, horizon: int = 20, target_atr: float = 2.0,
                   stop_atr: float = 1.0, cost: float = 0.004, ended: bool = False) -> pd.DataFrame:
    """prices: one symbol, sorted by date. atr_series aligned to prices. Returns frame aligned to prices.
    ended=True: the stock stopped trading while the market went on; open trades close at its last price."""
    o, h, l, c = (prices[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    res = _one(o, h, l, c, atr_series.to_numpy(float), horizon, target_atr, stop_atr, cost, ended)
    dates = prices["date"].to_numpy()
    df = pd.DataFrame(res, columns=["label", "hold_days", "entry", "exit", "ret_net", "r_mult"], index=prices.index)
    idx = np.arange(len(prices))
    exit_idx = np.where(np.isfinite(res[:, 1]), idx + np.nan_to_num(res[:, 1]).astype(int), -1)
    df["exit_date"] = pd.NaT
    ok = exit_idx >= 0
    df.loc[ok, "exit_date"] = dates[exit_idx[ok]]
    # information end for purging: the full horizon (conservative), not the actual exit
    end_idx = np.minimum(idx + horizon, len(prices) - 1)
    df["label_end"] = dates[end_idx]
    df.loc[~ok, "label_end"] = pd.NaT
    fwd = np.full(len(prices), np.nan)
    if len(prices) > horizon:
        fwd[: len(prices) - horizon] = np.log(c[horizon:] / o[1: len(prices) - horizon + 1])
    if ended and len(prices) > 1:
        tail = np.arange(max(len(prices) - horizon, 0), len(prices) - 1)
        fwd[tail] = np.log(c[-1] / o[tail + 1])
    df["fwd_ret"] = np.where(ok, fwd, np.nan)
    df["entry_date"] = pd.NaT
    df.loc[ok, "entry_date"] = dates[np.minimum(idx[ok] + 1, len(prices) - 1)]
    return df


def label_panel(prices: pd.DataFrame, feats: pd.DataFrame, horizon: int, target_atr: float, stop_atr: float,
                cost: float) -> pd.DataFrame:
    out = []
    fa = feats.set_index(["symbol", "date"])["atr"]
    tdays = pd.DatetimeIndex(sorted(prices["date"].unique()))
    # a stock counts as ended once the market has traded a full horizon past its last day
    gone_before = tdays[-horizon - 1] if len(tdays) > horizon else tdays[0]
    for sym, g in prices.sort_values("date").groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        a = fa.reindex(pd.MultiIndex.from_arrays([g["symbol"], g["date"]])).to_numpy()
        ended = bool(len(g)) and g["date"].iloc[-1] < gone_before
        lab = triple_barrier(g, pd.Series(a), horizon, target_atr, stop_atr, cost, ended)
        lab["symbol"], lab["date"] = sym, g["date"].values
        out.append(lab)
    return pd.concat(out, ignore_index=True)


def breakeven_hit_rate(target_atr: float, stop_atr: float, atr_pct: float = 0.02, cost: float = 0.004) -> float:
    """Hit rate at which barrier-only trades break even after costs (ignores time exits)."""
    win = target_atr * atr_pct - cost
    loss = stop_atr * atr_pct + cost
    return loss / (win + loss)
