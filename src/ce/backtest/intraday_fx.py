"""Intraday crypto rules and G10 forex carry, as pre-declared in reports/intraday_fx_plan.md.

Everything is a plain function of past data, so each can be checked for look-ahead by changing the future and
seeing that earlier positions do not move (tests/test_intraday_fx.py).

Crypto works on ``ce.data.crypto_hourly.day_table`` rows (symbol, day, o0, o12, c24). FX works on a wide frame of
USD per unit (ECB dates x currency) and on calendar-day policy rates (``ce.data.policy_rates``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CRYPTO_COST = 0.0025   # 0.20% round trip fee + 0.05% slippage allowance, per trade
FX_COST_RT = 0.0005    # 0.05% round trip -> 0.025% per unit traded each way


# ---------------------------------------------------------------- statistics
def nw_t(x, lags: int = 5) -> float:
    """t statistic of the mean with a Newey-West (Bartlett) variance."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else float("nan")


def alpha_t(y, x, lags: int = 5) -> dict:
    """OLS y = a + b x; intercept with a Newey-West t (HAC sandwich), and beta."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    u = y - X @ b
    g = X * u[:, None]
    s = g.T @ g
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        c = g[k:].T @ g[:-k]
        s += w * (c + c.T)
    cov = xtx_inv @ s @ xtx_inv
    return {"alpha_per_row": float(b[0]), "beta": float(b[1]), "t": float(b[0] / np.sqrt(cov[0, 0])), "rows": n}


def max_drawdown(r) -> float:
    eq = np.cumprod(1 + np.asarray(r, float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float((eq / peak - 1).min()) if len(eq) else float("nan")


def cagr(r, years: float) -> float:
    eq = float(np.prod(1 + np.asarray(r, float)))
    return float(eq ** (1 / years) - 1) if years > 0 and eq > 0 else float("nan")


def blocks(r, size: int = 20) -> np.ndarray:
    lr = np.log1p(np.asarray(r, float))
    n = len(lr) // size
    return np.expm1(lr[: n * size].reshape(n, size).sum(1)) if n else np.array([])


def summary(r: pd.Series, per_year: float) -> dict:
    r = r.astype(float)
    yrs = len(r) / per_year
    sd = r.std(ddof=1)
    return {"cagr": cagr(r, yrs), "max_drawdown": max_drawdown(r), "vol_ann": float(sd * np.sqrt(per_year)),
            "sharpe_ann": float(r.mean() / sd * np.sqrt(per_year)) if sd > 0 else float("nan"), "rows": len(r)}


# ---------------------------------------------------------------- crypto
def _per_day(trades: pd.DataFrame, days: pd.DataFrame) -> pd.Series:
    """Coin-trade results -> portfolio return per day: each coin with a complete day gets 1/N of capital."""
    n = days.groupby("day")["symbol"].nunique()
    tot = trades.groupby("day")["ret"].sum() if len(trades) else pd.Series(dtype=float)
    return (tot.reindex(n.index).fillna(0.0) / n).sort_index()


def rule_a_trades(days: pd.DataFrame, cost: float = CRYPTO_COST) -> pd.DataFrame:
    """Intraday momentum: sign of 00:00->12:00 return, held 12:00->24:00 UTC, same day."""
    d = days.copy()
    sig = np.sign(d["o12"] / d["o0"] - 1.0)
    d = d[sig != 0].assign(side=sig[sig != 0])
    d["gross"] = d["side"] * (d["c24"] / d["o12"] - 1.0)
    d["ret"] = d["gross"] - cost
    return d[["symbol", "day", "side", "gross", "ret"]].reset_index(drop=True)


def rule_b_trades(days: pd.DataFrame, cost: float = CRYPTO_COST) -> pd.DataFrame:
    """Weekend reversal: on Monday, the opposite of Sat 00:00 -> Mon 00:00, held Mon 00:00 -> Tue 00:00."""
    d = days.set_index(["symbol", "day"])
    mon = days[days["day"].dt.day_of_week == 0]
    sat_key = list(zip(mon["symbol"], mon["day"] - pd.Timedelta(days=2)))
    sat_o0 = d["o0"].reindex(sat_key).to_numpy()
    wk = mon["o0"].to_numpy() / sat_o0 - 1.0
    side = -np.sign(wk)
    out = mon.assign(side=side)
    out = out[np.isfinite(side) & (side != 0)]
    out["gross"] = out["side"] * (out["c24"] / out["o0"] - 1.0)
    out["ret"] = out["gross"] - cost
    return out[["symbol", "day", "side", "gross", "ret"]].reset_index(drop=True)


def always_long(days: pd.DataFrame, entry: str, mondays_only: bool = False,
                cost: float = CRYPTO_COST) -> pd.DataFrame:
    d = days[days["day"].dt.day_of_week == 0] if mondays_only else days
    d = d.assign(side=1.0, gross=d["c24"] / d[entry] - 1.0)
    d["ret"] = d["gross"] - cost
    return d[["symbol", "day", "side", "gross", "ret"]].reset_index(drop=True)


def basket_daily(days: pd.DataFrame) -> pd.Series:
    """Equal weight in every coin with a complete day, 00:00 -> 24:00 (buy and hold, rebalanced, no cost)."""
    return days.assign(r=days["c24"] / days["o0"] - 1.0).groupby("day")["r"].mean().sort_index()


def evaluate_crypto(days: pd.DataFrame, rule: str, n_trials: int) -> dict:
    from ce.autopilot.models import pass_bar

    if rule == "A":
        tr, base = rule_a_trades(days), always_long(days, "o12")
    else:
        tr, base = rule_b_trades(days), always_long(days, "o0", mondays_only=True)
    s = _per_day(tr, days)
    s_gross = _per_day(tr.assign(ret=tr["gross"]), days)
    b = _per_day(base, days)
    bh = basket_daily(days).reindex(s.index).fillna(0.0)
    mn = alpha_t(s.to_numpy(), bh.to_numpy())
    hedged = s - mn["beta"] * bh
    bar = pass_bar(blocks(hedged.to_numpy()), n_trials)
    diff_t = nw_t((s - b).to_numpy())
    long_side = tr[tr["side"] > 0]
    out = {
        "rule": rule, "days": int(len(s)), "first_day": str(s.index.min().date()), "last_day": str(s.index.max().date()),
        "trades": int(len(tr)), "hit_rate": float((tr["ret"] > 0).mean()), "avg_trade_after_cost": float(tr["ret"].mean()),
        "avg_trade_gross": float(tr["gross"].mean()), "long_trades": int(len(long_side)),
        "avg_long_trade_after_cost": float(long_side["ret"].mean()) if len(long_side) else float("nan"),
        "strategy": summary(s, 365), "strategy_gross": summary(s_gross, 365),
        "baseline_always_long": summary(b, 365), "baseline_trades": int(len(base)),
        "baseline_hit_rate": float((base["ret"] > 0).mean()), "baseline_avg_trade_after_cost": float(base["ret"].mean()),
        "buy_and_hold": summary(bh, 365),
        "vs_basket": mn, "vs_baseline_t": diff_t, "deflated_sharpe": bar,
    }
    out["pass"] = bool(mn["t"] > 2 and diff_t > 2 and bar.get("ok", False))
    return out


# ---------------------------------------------------------------- forex carry
def excess_returns(spot: pd.DataFrame, rates_cal: pd.DataFrame, base: str = "USD",
                   with_interest: bool = True) -> pd.DataFrame:
    """Daily return of holding each currency vs ``base`` from row t-1 to row t: spot change plus
    (rate_i - rate_base) x calendar days / 365, both rates as in force on day t-1. Base column = 0."""
    spot = spot.sort_index()
    sp = spot.pct_change()
    if with_interest:
        prev = spot.index[:-1]
        days = np.diff(spot.index.values).astype("timedelta64[D]").astype(float)
        r = rates_cal.reindex(prev)
        diff = r[spot.columns].sub(r[base], axis=0) / 100.0
        carry = diff.mul(days / 365.0, axis=0)
        carry.index = spot.index[1:]
        sp = sp.iloc[1:] + carry
    else:
        sp = sp.iloc[1:]
    sp[base] = 0.0
    return sp


def month_end_rows(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).max().to_numpy())


def rank_weights(score: pd.Series, n: int = 3) -> pd.Series:
    """Long top n (+1/n each), short bottom n (-1/n each); ties broken by symbol name."""
    s = score.dropna()
    s = s.loc[sorted(s.index)]
    order = s.sort_values(kind="mergesort").index
    w = pd.Series(0.0, index=score.index)
    if len(order) >= 2 * n:
        w[order[-n:]] = 1.0 / n
        w[order[:n]] = -1.0 / n
    return w


def carry_targets(rates_known_cal: pd.DataFrame, decision_days, currencies) -> pd.DataFrame:
    rk = rates_known_cal.reindex(pd.DatetimeIndex(decision_days))[list(currencies)]
    return pd.DataFrame([rank_weights(rk.loc[d]) for d in rk.index], index=rk.index)


def momentum_targets(xret: pd.DataFrame, decision_days, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    lr = np.log1p(xret.fillna(0.0)).cumsum()
    rows = []
    for d in decision_days:
        i = xret.index.get_loc(d)
        if i - lookback < 0:
            rows.append(pd.Series(np.nan, index=xret.columns))
            continue
        rows.append(rank_weights(lr.iloc[i - skip] - lr.iloc[i - lookback]))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(decision_days))


def book_returns(xret: pd.DataFrame, targets: pd.DataFrame, cost_rt: float = FX_COST_RT) -> tuple[pd.Series, pd.Series]:
    """Targets set at a decision row's close are traded at the next row's close, so they earn from the row after
    that. Cost: half the round trip on every unit traded. Returns (daily net return, turnover per row)."""
    w = targets.reindex(xret.index)
    w = w.shift(2).ffill().fillna(0.0)
    turn = w.diff().abs().sum(axis=1)
    turn.iloc[0] = w.iloc[0].abs().sum()
    r = (w * xret.fillna(0.0)).sum(axis=1) - turn * cost_rt / 2
    return r, turn


def evaluate_carry(spot: pd.DataFrame, rates_cal: pd.DataFrame, start, end, n_trials: int) -> dict:
    from ce.autopilot.models import pass_bar
    from ce.data.policy_rates import rates_known

    cur = list(spot.columns) + ["USD"]
    xi = excess_returns(spot, rates_cal, with_interest=True)[cur]
    xs = excess_returns(spot, rates_cal, with_interest=False)[cur]
    dec = month_end_rows(xi.index)
    tc = carry_targets(rates_known(rates_cal), dec, cur)
    tm = momentum_targets(xi, dec)
    sel = (xi.index >= pd.Timestamp(start)) & (xi.index <= pd.Timestamp(end))
    # only trade from the first decision inside the window
    first = dec[dec >= pd.Timestamp(start)][0]
    tc, tm = tc[tc.index >= first], tm[tm.index >= first]
    rc, turn_c = book_returns(xi, tc)
    rs, _ = book_returns(xs, tc)
    rm, turn_m = book_returns(xi, tm)
    bh = xi[list(spot.columns)].mean(1)
    win = xi.index[sel & (xi.index > xi.index[xi.index.get_loc(first) + 1])]
    rc, rs, rm, bh = rc[win], rs[win], rm[win], bh[win]
    per_year = len(win) / ((win[-1] - win[0]).days / 365.25)
    mn = alpha_t(rc.to_numpy(), bh.to_numpy())
    hedged = rc - mn["beta"] * bh
    bar = pass_bar(blocks(hedged.to_numpy()), n_trials)
    diff_t = nw_t((rc - rm).to_numpy())
    monthly = (1 + rc).groupby(rc.index.to_period("M")).prod() - 1
    out = {
        "first_row": str(win[0].date()), "last_row": str(win[-1].date()), "rows": int(len(win)),
        "rebalances": int((turn_c[win] > 1e-12).sum()), "months": int(len(monthly)),
        "hit_rate_months": float((monthly > 0).mean()), "avg_month_after_cost": float(monthly.mean()),
        "turnover_per_year": float(turn_c[win].sum() / (len(win) / per_year)),
        "carry": summary(rc, per_year), "carry_spot_only": summary(rs, per_year),
        "momentum_12_1": summary(rm, per_year), "momentum_turnover_per_year": float(turn_m[win].sum() / (len(win) / per_year)),
        "buy_and_hold": summary(bh, per_year), "interest_part_ann": float((rc - rs).mean() * per_year),
        "vs_basket": mn, "vs_momentum_t": diff_t, "deflated_sharpe": bar,
        "avg_rate_gap_long_minus_short": float(_avg_gap(rates_known(rates_cal), tc, cur)),
        "positions_last_test_month": {k: float(v) for k, v in tc.iloc[-1].items() if v != 0},
    }
    out["pass"] = bool(mn["t"] > 2 and diff_t > 2 and bar.get("ok", False))
    return out


def _avg_gap(rk: pd.DataFrame, targets: pd.DataFrame, cur) -> float:
    r = rk.reindex(targets.index)[cur]
    lg = (r * (targets > 0)).sum(axis=1) / 3
    sh = (r * (targets < 0)).sum(axis=1) / 3
    return float((lg - sh).mean())
