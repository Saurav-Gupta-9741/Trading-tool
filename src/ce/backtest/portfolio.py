"""Risk layer applied to a paper portfolio (plan section 10).

Enter at the open of the day after the signal; size so the stop risks `risk_per_trade` of equity (notional capped at
20% of equity and by cash); max 8 open positions, max 2 per known sector; no new entries when India VIX is above its own
expanding 90th percentile; optional skip of signals within 2 days before results. Costs: half the round trip on entry,
half on exit. Marked to market at each close.

Circuit locks (when daily OHLC bars are passed as ``prices``): a day is "locked" for a stock when its range is nil
(high - low <= lock_range_frac x close), i.e. it sat at a circuit limit and nobody could trade. No circuit percentages
are assumed; locks are read from the prices. An entry whose entry day is locked is skipped (no buying a limit-up
stock); an exit (stop, target or time) whose exit day is locked is delayed to the next day the stock is not locked and
filled at that day's open. If the lock outlasts the data, the position is closed at the last close on record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ce.risk.filters import results_blackout

# Default tolerance for a circuit-locked day: high - low at most this fraction of the close (1 bp). Settings may
# override it with a `lock_range_frac` attribute.
LOCK_RANGE_FRAC = 1e-4


def locked_days(prices: pd.DataFrame, frac: float = LOCK_RANGE_FRAC) -> pd.DataFrame:
    """Wide date x symbol frame: True where the stock traded but was locked (range <= frac x close). Days with no
    bar (halts, missing data) are False."""
    p = prices[["date", "symbol", "high", "low", "close"]]
    lk = ((p["high"] - p["low"]) <= frac * p["close"].abs()) & p[["high", "low", "close"]].notna().all(axis=1)
    return p.assign(locked=lk).pivot_table(index="date", columns="symbol", values="locked", aggfunc="max").fillna(False).astype(bool)


def apply_circuit_locks(sig: pd.DataFrame, prices: pd.DataFrame, frac: float = LOCK_RANGE_FRAC) -> pd.DataFrame:
    """Drop signals whose entry day is locked; move exits that fall on a locked day to the open of the next unlocked
    day. Adds ``exit_delay_days`` (trading days the exit was pushed back) and ``exit_unfilled`` (lock never lifted
    in the data; exit at the last close)."""
    sig = sig.reset_index(drop=True)
    sig["exit_delay_days"] = 0
    sig["exit_unfilled"] = False
    if sig.empty:
        return sig
    if prices.duplicated(["date", "symbol"]).any():
        return _apply_circuit_locks_wide(sig, prices, frac)
    # per stock: its own bars, sorted by date (a day the stock has no bar is never locked and never tradable)
    want = set(sig["symbol"])
    p = prices[prices["symbol"].isin(want)][["date", "symbol", "open", "high", "low", "close"]].sort_values("date")
    bars = {}
    for sym, g in p.groupby("symbol", sort=False):
        h, l, c = (g[k].to_numpy(float) for k in ("high", "low", "close"))
        locked = ((h - l) <= frac * np.abs(c)) & ~np.isnan(h) & ~np.isnan(l) & ~np.isnan(c)   # as locked_days
        dt = pd.DatetimeIndex(g["date"])
        bars[sym] = (dt, dt.as_unit("ns").asi8, g["open"].to_numpy(float), c, locked)

    def row_of(ns, when):        # position of the stock's bar on that day, -1 if it has none
        if pd.isna(when):
            return -1
        x = pd.Timestamp(when).as_unit("ns").value
        k = int(np.searchsorted(ns, x))
        return k if k < len(ns) and ns[k] == x else -1

    keep = np.ones(len(sig), bool)
    for i, (sym, ed, xd) in enumerate(zip(sig["symbol"], sig["entry_date"], sig["exit_date"])):
        if sym not in bars:
            continue
        d, ns, o, c, locked = bars[sym]
        k = row_of(ns, ed)
        if k >= 0 and locked[k]:
            keep[i] = False
            continue
        k = row_of(ns, xd)
        if k < 0 or not locked[k]:
            continue
        has_open = ~np.isnan(o)
        tradable = has_open & ~locked
        later = np.flatnonzero(tradable & (d > xd))
        j = sig.index[i]
        if len(later):
            m = later[0]
            sig.at[j, "exit"] = float(o[m])
        else:
            m = np.flatnonzero(~np.isnan(c))[-1]
            sig.at[j, "exit"] = float(c[m])
            sig.at[j, "exit_unfilled"] = True
        nd = d[m]
        sig.at[j, "exit_delay_days"] = int((has_open & (d > xd) & (d <= nd)).sum())
        sig.at[j, "exit_date"] = nd
    return sig[keep]


def _apply_circuit_locks_wide(sig: pd.DataFrame, prices: pd.DataFrame, frac: float) -> pd.DataFrame:
    """``apply_circuit_locks`` on wide date x symbol tables (used when a stock has two bars on one day)."""
    lk = locked_days(prices, frac)
    opens = prices.pivot_table(index="date", columns="symbol", values="open", aggfunc="last")
    cls = prices.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    keep = np.ones(len(sig), bool)
    for i, (sym, ed, xd) in enumerate(zip(sig["symbol"], sig["entry_date"], sig["exit_date"])):
        if sym not in lk.columns:
            continue
        col = lk[sym]
        if ed in col.index and col.at[ed]:
            keep[i] = False
            continue
        if pd.isna(xd) or xd not in col.index or not col.at[xd]:
            continue
        o = opens[sym]
        tradable = o.notna() & ~col
        later = tradable.index[(tradable.index > xd) & tradable.to_numpy()]
        j = sig.index[i]
        if len(later):
            nd = later[0]
            sig.at[j, "exit"] = float(o.at[nd])
        else:
            c = cls[sym].dropna()
            nd = c.index[-1]
            sig.at[j, "exit"] = float(c.iloc[-1])
            sig.at[j, "exit_unfilled"] = True
        traded = o.index[o.notna().to_numpy()]
        sig.at[j, "exit_delay_days"] = int(((traded > xd) & (traded <= nd)).sum())
        sig.at[j, "exit_date"] = nd
    return sig[keep]


def simulate(signals: pd.DataFrame, closes: pd.DataFrame, s, levels=("HIGH",), results_calendar: pd.DataFrame | None = None,
             cost: float | None = None, prices: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """signals: OOS rows (symbol, date, level, prob, entry_date, exit_date, entry, exit, atr, sector, vix_pct).
    closes: wide frame date x symbol of closes for marking to market. prices: optional long daily bars (date, symbol,
    open, high, low, close); when given, circuit-locked entry/exit days are handled (see module doc).
    Returns (equity curve, trades)."""
    cost = s.cost_round_trip if cost is None else cost
    sig = signals[signals["level"].isin(levels)].copy()
    if results_calendar is not None and len(results_calendar):
        sig = sig[~results_blackout(sig, results_calendar, getattr(s, "results_blackout_days", 2), closes.index)]
    if prices is not None:
        sig = apply_circuit_locks(sig, prices, getattr(s, "lock_range_frac", LOCK_RANGE_FRAC))
    sig = sig.sort_values(["entry_date", "prob"], ascending=[True, False])
    # only the columns the loop reads (row tuples of a wide frame are slow to build)
    used = ["symbol", "date", "entry_date", "exit_date", "entry", "exit", "atr", "sector", "vix_pct", "label", "prob",
            "level", "exit_delay_days", "exit_unfilled"]
    by_day = {d: g for d, g in sig[[c for c in sig.columns if c in used]].groupby("entry_date")}
    dates = closes.index[(closes.index >= signals["date"].min()) & (closes.index <= max(signals["exit_date"].max(), sig["exit_date"].max() if len(sig) else signals["exit_date"].max()))]
    # closes looked up by position (same values as closes.at[d, k])
    cv = closes.to_numpy()
    ri = {d: i for i, d in enumerate(closes.index)}
    ci = {k: j for j, k in enumerate(closes.columns)}
    cash, pos, trades, curve = s.capital, {}, [], []
    equity = cash   # sizing equity: marked at the previous day's closes (nothing of day d is known at its open)
    for d in dates:
        # 1) entries at the OPEN of d (signals from d-1), sized from the previous close's equity, with the cash and
        #    slots held at the open, i.e. before any of day d's exits.
        if d in by_day:
            for r in by_day[d].itertuples():
                if len(pos) >= s.max_positions:
                    break
                if r.symbol in pos:
                    continue
                # "UNKNOWN" is no sector: India's map holds only today's Nifty 100, so one shared "UNKNOWN" bucket
                # would cap exactly the stocks that never made the index (a look-ahead)
                if (isinstance(r.sector, str) and r.sector != "UNKNOWN"
                        and sum(p["sector"] == r.sector for p in pos.values()) >= s.max_per_sector):
                    continue
                if np.isfinite(r.vix_pct) and r.vix_pct > s.vix_pause_pct:
                    continue
                stop_dist = s.stop_atr * r.atr
                shares = np.floor(min(s.risk_per_trade * equity / stop_dist, 0.20 * equity / r.entry,
                                      cash / (r.entry * (1 + cost / 2))))
                if shares <= 0:
                    continue
                basis = shares * r.entry * (1 + cost / 2)
                cash -= basis
                pos[r.symbol] = {"shares": shares, "exit": r.exit, "exit_date": r.exit_date, "sector": r.sector,
                                 "cost_basis": basis, "row": {"symbol": r.symbol, "date": r.date, "entry_date": r.entry_date,
                                                              "exit_date": r.exit_date, "entry": r.entry, "exit": r.exit,
                                                              "label": r.label, "prob": r.prob, "level": r.level,
                                                              "exit_delay_days": getattr(r, "exit_delay_days", 0),
                                                              "exit_unfilled": getattr(r, "exit_unfilled", False)}}
        # 2) exits during / at the close of d (stop, target, time; locked-day exits already moved by apply_circuit_locks)
        for sym in [k for k, p in pos.items() if p["exit_date"] <= d]:
            p = pos.pop(sym)
            proceeds = p["shares"] * p["exit"] * (1 - cost / 2)
            cash += proceeds
            trades.append({**p["row"], "shares": p["shares"], "pnl": proceeds - p["cost_basis"],
                           "ret_trade": proceeds / p["cost_basis"] - 1})
        row = cv[ri[d]]
        mtm = cash + sum(p["shares"] * row[ci[k]] for k, p in pos.items() if np.isfinite(row[ci[k]]))
        curve.append({"date": d, "equity": mtm, "open_positions": len(pos)})
        equity = mtm
    eq = pd.DataFrame(curve).set_index("date")
    return eq, pd.DataFrame(trades)


def max_drawdown(series: pd.Series) -> float:
    peak = series.cummax()
    return float((series / peak - 1).min())


def cagr(series: pd.Series) -> float:
    if len(series) < 2:
        return float("nan")
    yrs = (series.index[-1] - series.index[0]).days / 365.25
    return float((series.iloc[-1] / series.iloc[0]) ** (1 / yrs) - 1) if yrs > 0 else float("nan")
