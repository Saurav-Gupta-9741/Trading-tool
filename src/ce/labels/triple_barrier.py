"""Triple-barrier labels.

Decision at the close of day t (ATR known at t). Entry at the OPEN of day t+1. Barriers:
  upper = entry + target_atr * ATR_t,  lower = entry - stop_atr * ATR_t,  time = close of day t+horizon.
Rules for daily bars (conservative):
  * gap through a barrier at a later open exits at that open;
  * if a day's range touches both barriers, the stop is assumed hit first.
label = 1 if the upper barrier is hit first, else 0. Net return subtracts the round-trip cost.
Rows whose full horizon is not yet in the data get NaN (unresolved), never a guess. The exception is a stock that has
stopped trading (delisted, merged, renamed) while the market went on: its open trades are closed at the last price we
have, so trades into a collapse such as a delisting still count (no survivorship bias). In ``label_panel`` such a cut
short row's ``label_end`` is the day the end becomes known (more than a full horizon of market days after the last bar).
Circuit locks (optional, setting ``label_lock_aware``; same lock test as the paper portfolio, see
``ce.backtest.portfolio``): a row whose entry day is locked gets no label (NaN); an exit (barrier or time) that falls
on a locked day is filled at the open of the next unlocked day instead. If the lock outlasts the data the row stays
unresolved (NaN), unless the stock has ended, when it closes at the last close on record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ce.backtest.portfolio import LOCK_RANGE_FRAC


def _lock_arrays(o, h, l, c, frac, grp_end=None):
    """Locked flags (same test as ``portfolio.locked_days``) and, per day, the index of the first tradable
    (unlocked, with an open) day at or after it within the same stock (-1 if none). ``grp_end``: per row, the
    (exclusive) end index of its stock's block when several stocks are stacked; None = one stock."""
    lk = ((h - l) <= frac * np.abs(c)) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    pos = np.flatnonzero(~lk & np.isfinite(o))
    if not len(pos):
        return lk, np.full(len(c), -1)
    i = np.searchsorted(pos, np.arange(len(c)))
    nxt = np.where(i < len(pos), pos[np.minimum(i, len(pos) - 1)], -1)
    if grp_end is not None:
        nxt = np.where(nxt < grp_end, nxt, -1)
    return lk, nxt


def _barriers(o, h, l, c, a, grp_end, last_t, horizon, up_k, dn_k, cost, ended, lk=None, nxt=None):
    """Triple-barrier outcome of every row, vectorised over rows (one pass per day of the horizon).

    Rows of several stocks may be stacked (each stock's block sorted by date): ``grp_end`` is, per row, the exclusive
    end index of its block, ``last_t`` the exclusive end of the rows that get a trade (block end - 1 for an ended
    stock, block end - horizon otherwise) and ``ended`` the per-row ended flag. Same rules, same arithmetic and so the
    same numbers as walking each row day by day: gap through a barrier at a later open exits at that open; a day
    touching both barriers counts as the stop."""
    n = len(c)
    out = np.full((n, 6), np.nan)  # label, exit_idx_offset, entry, exit, ret_net, r_mult
    t = np.arange(n)
    with np.errstate(invalid="ignore"):
        ok = (t < last_t) & np.isfinite(a) & (a > 0)
    if lk is not None:
        ok &= ~lk[np.minimum(t + 1, n - 1)]   # entry day locked: cannot buy
    t = t[ok]
    if not len(t):
        return out
    at = a[t]
    hz = np.minimum(horizon, grp_end[t] - 1 - t)
    entry = o[t + 1]
    up, dn = entry + up_k * at, entry - dn_k * at
    lab = np.zeros(len(t))
    ex = np.full(len(t), np.nan)
    k_hit = hz.copy()
    live = np.arange(len(t))            # rows still in the trade; each day only these are looked at
    for k in range(1, int(hz.max()) + 1):
        live = live[hz[live] >= k]
        if not len(live):
            break
        j = t[live] + k
        oj, lj, hj = o[j], l[j], h[j]
        dn_, up_ = dn[live], up[live]
        steps = []
        if k > 1:
            steps += [(oj <= dn_, oj, 0.0), (oj >= up_, oj, 1.0)]
        steps += [(lj <= dn_, dn_, 0.0), (hj >= up_, up_, 1.0)]
        rest = np.ones(len(live), bool)
        for cond, price, won in steps:
            m = rest & cond
            hit = live[m]
            ex[hit], k_hit[hit], lab[hit] = price[m], k, won
            rest &= ~m
        live = live[rest]
    timed = np.isnan(ex)
    ex[timed] = c[(t + hz)[timed]]
    lab[timed] = 0.0
    keep = np.ones(len(t), bool)
    if lk is not None:
        ix = t + k_hit
        moved = lk[ix]
        m_ = nxt[ix]
        fill = moved & (m_ >= 0)
        ex[fill], k_hit[fill] = o[m_[fill]], (m_ - t)[fill]
        stale = moved & (m_ < 0) & ended[t]
        last = grp_end[t] - 1
        ex[stale], k_hit[stale] = c[last[stale]], (last - t)[stale]
        keep = ~(moved & (m_ < 0) & ~ended[t])   # lock outlasts the data: unresolved
    # half the round-trip cost on the money paid, half on the money received
    ret = ex * (1 - cost / 2) / entry - 1 - cost / 2
    r_mult = (ex * (1 - cost / 2) - entry * (1 + cost / 2)) / (dn_k * at)
    res = np.column_stack([lab, k_hit.astype(float), entry, ex, ret, r_mult])
    out[t[keep]] = res[keep]
    return out


def _one(o, h, l, c, a, horizon, up_k, dn_k, cost, ended=False, lk=None, nxt=None):
    """One stock's rows (sorted by date): see ``_barriers``."""
    n = len(c)
    o, h, l, c, a = (np.asarray(x, float) for x in (o, h, l, c, a))
    return _barriers(o, h, l, c, a, np.full(n, n), (n - 1) if ended else (n - horizon), horizon, up_k, dn_k, cost,
                     np.full(n, bool(ended)), lk, nxt)


def _frame(res, dates, horizon, grp_start, grp_end, close, open_, ended, lock_aware, index=None):
    """Turn barrier outcomes into the label frame (all rows; stacked stocks allowed, see ``_barriers``)."""
    n = len(res)
    df = pd.DataFrame(res, columns=["label", "hold_days", "entry", "exit", "ret_net", "r_mult"], index=index)
    idx = np.arange(n)
    exit_idx = np.where(np.isfinite(res[:, 1]), idx + np.nan_to_num(res[:, 1]).astype(int), -1)
    ok = exit_idx >= 0
    nat = np.full(n, np.datetime64("NaT"), dates.dtype)
    # exit and entry dates are nanosecond datetimes, as they always were (a NaT column filled in later)
    df["exit_date"] = (np.where(ok, dates[np.where(ok, exit_idx, 0)], nat) if n else nat).astype("datetime64[ns]")
    # information end for purging: the full horizon (conservative), not the actual exit
    end_idx = np.minimum(idx + horizon, grp_end - 1)
    if lock_aware:  # an exit delayed by a lock past the horizon extends the information end
        end_idx = np.maximum(end_idx, exit_idx)
    df["label_end"] = np.where(ok, dates[end_idx], nat) if n else nat
    fwd = np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        reg = idx + horizon < grp_end
        fwd[reg] = np.log(close[idx[reg] + horizon] / open_[idx[reg] + 1])
        tail = ended & (idx + horizon >= grp_end) & (idx < grp_end - 1)
        fwd[tail] = np.log(close[grp_end[tail] - 1] / open_[idx[tail] + 1])
    df["fwd_ret"] = np.where(ok, fwd, np.nan)
    df["entry_date"] = (np.where(ok, dates[np.minimum(idx + 1, grp_end - 1)], nat) if n else nat).astype("datetime64[ns]")
    return df


def triple_barrier(prices: pd.DataFrame, atr_series: pd.Series, horizon: int = 20, target_atr: float = 2.0,
                   stop_atr: float = 1.0, cost: float = 0.004, ended: bool = False,
                   lock_frac: float | None = None) -> pd.DataFrame:
    """prices: one symbol, sorted by date. atr_series aligned to prices. Returns frame aligned to prices.
    ended=True: the stock stopped trading while the market went on; open trades close at its last price.
    lock_frac: None = ignore circuit locks; else the lock tolerance (see module doc)."""
    o, h, l, c = (prices[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    lk, nxt = _lock_arrays(o, h, l, c, lock_frac) if lock_frac is not None else (None, None)
    res = _one(o, h, l, c, atr_series.to_numpy(float), horizon, target_atr, stop_atr, cost, ended, lk, nxt)
    n = len(prices)
    return _frame(res, prices["date"].to_numpy(), horizon, np.zeros(n, int), np.full(n, n), c, o,
                  np.full(n, bool(ended)), lock_frac is not None, prices.index)


def label_panel(prices: pd.DataFrame, feats: pd.DataFrame, horizon: int, target_atr: float, stop_atr: float,
                cost: float, lock_aware: bool = False, lock_frac: float | None = None) -> pd.DataFrame:
    """lock_aware: handle circuit-locked days (module doc); lock_frac defaults to the portfolio's LOCK_RANGE_FRAC.
    All stocks are labelled in one vectorised pass; rows come out stock by stock (in order of first appearance by
    date), each stock's rows by date."""
    frac = (LOCK_RANGE_FRAC if lock_frac is None else lock_frac) if lock_aware else None
    cols = ["label", "hold_days", "entry", "exit", "ret_net", "r_mult", "exit_date", "label_end", "fwd_ret",
            "entry_date", "symbol", "date"]
    if not len(prices):
        return pd.DataFrame(columns=cols)
    tdays = pd.DatetimeIndex(sorted(prices["date"].unique()))
    # a stock counts as ended once the market has traded a full horizon past its last day
    gone_before = tdays[-horizon - 1] if len(tdays) > horizon else tdays[0]
    p = prices.sort_values("date")
    codes, uniq = pd.factorize(p["symbol"])            # codes in order of first appearance, like groupby(sort=False)
    p = p.iloc[np.argsort(codes, kind="stable")].reset_index(drop=True)
    codes = np.sort(codes, kind="stable")
    n = len(p)
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    ends = np.r_[starts[1:], n]
    size = ends - starts
    grp_start, grp_end = np.repeat(starts, size), np.repeat(ends, size)
    dates = p["date"].to_numpy()
    ended = np.repeat(dates[ends - 1] < np.asarray(gone_before, dtype=dates.dtype), size)
    fa = feats[["symbol", "date", "atr"]].set_index(["symbol", "date"])["atr"]
    a = fa.reindex(pd.MultiIndex.from_arrays([p["symbol"], p["date"]])).to_numpy(float)
    o, h, l, c = (p[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    lk, nxt = _lock_arrays(o, h, l, c, frac, grp_end) if frac is not None else (None, None)
    last_t = np.where(ended, grp_end - 1, grp_end - horizon)
    res = _barriers(o, h, l, c, a, grp_end, last_t, horizon, target_atr, stop_atr, cost, ended, lk, nxt)
    out = _frame(res, dates, horizon, grp_start, grp_end, c, o, ended, frac is not None)
    # An ended stock's tail rows (window cut short by its last bar) are closed at its last close. That outcome is known
    # only once the market has traded past the bar by more than a full horizon (the ``ended`` test above), not on the
    # bar itself, so their information end (purge, research mask, "resolved before") is moved to that day.
    tail = ended & (np.arange(n) + horizon >= grp_end) & out["label_end"].notna().to_numpy()
    if tail.any():
        le = out["label_end"].to_numpy().copy()
        p_last = tdays.searchsorted(dates[grp_end[tail] - 1])
        known = tdays[np.minimum(p_last + horizon + 1, len(tdays) - 1)].to_numpy().astype(le.dtype)
        le[tail] = np.maximum(le[tail], known)
        out["label_end"] = le
    out["symbol"] = p["symbol"].to_numpy()
    out["date"] = dates
    return out


def breakeven_hit_rate(target_atr: float, stop_atr: float, atr_pct: float = 0.02, cost: float = 0.004) -> float:
    """Hit rate at which barrier-only trades break even after costs (ignores time exits)."""
    win = target_atr * atr_pct - cost
    loss = stop_atr * atr_pct + cost
    return loss / (win + loss)
