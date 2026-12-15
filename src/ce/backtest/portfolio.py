"""Risk layer applied to a paper portfolio (plan section 10).

Enter at the open of the day after the signal; size so the stop risks `risk_per_trade` of equity (notional capped at
20% of equity and by cash); max 8 open positions, max 2 per sector; no new entries when India VIX is above its own
expanding 90th percentile; optional skip of signals within 2 days before results. Costs: half the round trip on entry,
half on exit. Marked to market at each close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(signals: pd.DataFrame, closes: pd.DataFrame, s, levels=("HIGH",), results_calendar: pd.DataFrame | None = None,
             cost: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """signals: OOS rows (symbol, date, level, prob, entry_date, exit_date, entry, exit, atr, sector, vix_pct).
    closes: wide frame date x symbol of closes for marking to market. Returns (equity curve, trades)."""
    cost = s.cost_round_trip if cost is None else cost
    sig = signals[signals["level"].isin(levels)].copy()
    if results_calendar is not None and len(results_calendar):
        rc = results_calendar.copy()
        rc["date"] = pd.to_datetime(rc["date"])
        merged = sig.merge(rc.rename(columns={"date": "res_date"}), on="symbol", how="left")
        dd = (merged["res_date"] - merged["date"]).dt.days
        near = merged[(dd >= 0) & (dd <= 3)][["symbol", "date"]].drop_duplicates()
        sig = sig.merge(near.assign(_skip=1), on=["symbol", "date"], how="left")
        sig = sig[sig["_skip"].isna()].drop(columns="_skip")
    sig = sig.sort_values(["entry_date", "prob"], ascending=[True, False])
    by_day = {d: g for d, g in sig.groupby("entry_date")}
    dates = closes.index[(closes.index >= signals["date"].min()) & (closes.index <= signals["exit_date"].max())]
    cash, pos, trades, curve = s.capital, {}, [], []
    for d in dates:
        # exits first (at the recorded exit price on the exit date)
        for sym in [k for k, p in pos.items() if p["exit_date"] <= d]:
            p = pos.pop(sym)
            proceeds = p["shares"] * p["exit"] * (1 - cost / 2)
            cash += proceeds
            trades.append({**p["row"], "shares": p["shares"], "pnl": proceeds - p["cost_basis"],
                           "ret_trade": proceeds / p["cost_basis"] - 1})
        equity = cash + sum(p["shares"] * closes.at[d, k] for k, p in pos.items() if np.isfinite(closes.at[d, k]))
        if d in by_day:
            for r in by_day[d].itertuples():
                if len(pos) >= s.max_positions:
                    break
                if r.symbol in pos:
                    continue
                if sum(p["sector"] == r.sector for p in pos.values()) >= s.max_per_sector:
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
                                                              "label": r.label, "prob": r.prob, "level": r.level}}
        mtm = cash + sum(p["shares"] * closes.at[d, k] for k, p in pos.items() if np.isfinite(closes.at[d, k]))
        curve.append({"date": d, "equity": mtm, "open_positions": len(pos)})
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
