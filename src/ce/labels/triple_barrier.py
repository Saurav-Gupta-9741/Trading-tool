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
Circuit locks (optional, setting ``label_lock_aware``; same lock test as the paper portfolio, see
``ce.backtest.portfolio``): a row whose entry day is locked gets no label (NaN); an exit (barrier or time) that falls
on a locked day is filled at the open of the next unlocked day instead. If the lock outlasts the data the row stays
unresolved (NaN), unless the stock has ended, when it closes at the last close on record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ce.backtest.portfolio import LOCK_RANGE_FRAC


def _lock_arrays(o, h, l, c, frac):
    """Locked flags (same test as ``portfolio.locked_days``) and, per day, the index of the first tradable
    (unlocked, with an open) day at or after it (-1 if none)."""
    lk = ((h - l) <= frac * np.abs(c)) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    pos = np.flatnonzero(~lk & np.isfinite(o))
    if not len(pos):
        return lk, np.full(len(c), -1)
    i = np.searchsorted(pos, np.arange(len(c)))
    return lk, np.where(i < len(pos), pos[np.minimum(i, len(pos) - 1)], -1)


def _one(o, h, l, c, a, horizon, up_k, dn_k, cost, ended=False, lk=None, nxt=None):
    n = len(c)
    out = np.full((n, 6), np.nan)  # label, exit_idx_offset, entry, exit, ret_net, r_mult
    for t in range((n - 1) if ended else (n - horizon)):
        if not np.isfinite(a[t]) or a[t] <= 0:
            continue
        if lk is not None and lk[t + 1]:
            continue  # entry day locked: cannot buy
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
        if lk is not None and lk[t + k_hit]:
            m = nxt[t + k_hit]
            if m >= 0:
                ex, k_hit = o[m], m - t
            elif ended:
                ex, k_hit = c[n - 1], n - 1 - t
            else:
                continue  # lock outlasts the data: unresolved
        # half the round-trip cost on the money paid, half on the money received
        ret = ex * (1 - cost / 2) / entry - 1 - cost / 2
        r_mult = (ex * (1 - cost / 2) - entry * (1 + cost / 2)) / (dn_k * a[t])
        out[t] = (lab, k_hit, entry, ex, ret, r_mult)
    return out


def triple_barrier(prices: pd.DataFrame, atr_series: pd.Series, horizon: int = 20, target_atr: float = 2.0,
                   stop_atr: float = 1.0, cost: float = 0.004, ended: bool = False,
                   lock_frac: float | None = None) -> pd.DataFrame:
    """prices: one symbol, sorted by date. atr_series aligned to prices. Returns frame aligned to prices.
    ended=True: the stock stopped trading while the market went on; open trades close at its last price.
    lock_frac: None = ignore circuit locks; else the lock tolerance (see module doc)."""
    o, h, l, c = (prices[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    lk, nxt = _lock_arrays(o, h, l, c, lock_frac) if lock_frac is not None else (None, None)
    res = _one(o, h, l, c, atr_series.to_numpy(float), horizon, target_atr, stop_atr, cost, ended, lk, nxt)
    dates = prices["date"].to_numpy()
    df = pd.DataFrame(res, columns=["label", "hold_days", "entry", "exit", "ret_net", "r_mult"], index=prices.index)
    idx = np.arange(len(prices))
    exit_idx = np.where(np.isfinite(res[:, 1]), idx + np.nan_to_num(res[:, 1]).astype(int), -1)
    df["exit_date"] = pd.NaT
    ok = exit_idx >= 0
    df.loc[ok, "exit_date"] = dates[exit_idx[ok]]
    # information end for purging: the full horizon (conservative), not the actual exit
    end_idx = np.minimum(idx + horizon, len(prices) - 1)
    if lock_frac is not None:  # an exit delayed by a lock past the horizon extends the information end
        end_idx = np.maximum(end_idx, exit_idx)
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
                cost: float, lock_aware: bool = False, lock_frac: float | None = None) -> pd.DataFrame:
    """lock_aware: handle circuit-locked days (module doc); lock_frac defaults to the portfolio's LOCK_RANGE_FRAC."""
    frac = (LOCK_RANGE_FRAC if lock_frac is None else lock_frac) if lock_aware else None
    out = []
    fa = feats.set_index(["symbol", "date"])["atr"]
    tdays = pd.DatetimeIndex(sorted(prices["date"].unique()))
    # a stock counts as ended once the market has traded a full horizon past its last day
    gone_before = tdays[-horizon - 1] if len(tdays) > horizon else tdays[0]
    for sym, g in prices.sort_values("date").groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        a = fa.reindex(pd.MultiIndex.from_arrays([g["symbol"], g["date"]])).to_numpy()
        ended = bool(len(g)) and g["date"].iloc[-1] < gone_before
        lab = triple_barrier(g, pd.Series(a), horizon, target_atr, stop_atr, cost, ended, frac)
        lab["symbol"], lab["date"] = sym, g["date"].values
        out.append(lab)
    return pd.concat(out, ignore_index=True)


def breakeven_hit_rate(target_atr: float, stop_atr: float, atr_pct: float = 0.02, cost: float = 0.004) -> float:
    """Hit rate at which barrier-only trades break even after costs (ignores time exits)."""
    win = target_atr * atr_pct - cost
    loss = stop_atr * atr_pct + cost
    return loss / (win + loss)
