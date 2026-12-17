"""Kit: a long market closure (a whole Monday-to-Friday week with no trading, nine calendar days with the weekends)
inside many trades' 20-day windows. Hold periods are counted in trading days, nothing crashes on the missing dates,
and trades that end before the closure are untouched."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from ce.backtest.ranked import simulate_ranked
from kits.scenarios import KIT_SETTINGS, clean, numeric_inf_cols, raw_market

S = KIT_SETTINGS
WEEK = pd.bdate_range("2016-08-29", "2016-09-02")        # Monday to Friday
H = S.horizon


def _close_market(m):
    m = dict(m)
    for k in ("prices", "index", "macro", "sectors"):
        if k in m:
            m[k] = m[k][~m[k]["date"].isin(WEEK)].reset_index(drop=True)
    return m


@pytest.fixture(scope="module")
def kit():
    base = clean(raw_market())
    shut = _close_market(base)
    return {"base": build_panel(base, S), "shut": build_panel(shut, S), "m": shut}


def test_no_rows_on_closed_days_and_nothing_infinite(kit):
    P = kit["shut"]
    assert not P["date"].isin(WEEK).any()
    assert not P["exit_date"].isin(WEEK).any() and not P["entry_date"].isin(WEEK).any()
    assert numeric_inf_cols(P) == []


def _crossing(P):
    """Rows (per symbol) whose trade window t+1..t+H spans the closure, with their position in the symbol's bars;
    and each symbol's own trading dates."""
    out, own = [], {}
    for sym, g in P.sort_values("date").groupby("symbol"):
        g = g.reset_index(drop=True)
        own[sym] = g["date"].to_numpy()
        i = int(np.searchsorted(own[sym], np.datetime64(WEEK[0])))   # first bar after the closure
        out.append(g.iloc[max(i - H, 0): i].assign(pos=np.arange(max(i - H, 0), i)))
    return pd.concat(out, ignore_index=True), own


def test_trades_across_the_closure_resolve_with_hold_days_in_trading_days(kit):
    X, own = _crossing(kit["shut"])
    ok = X["atr"].gt(0) & ~X["bad_window"].astype(bool)
    assert ok.sum() > 0.9 * len(X)
    assert X.loc[ok, "label"].notna().all()
    assert (X.loc[ok, "hold_days"] <= H).all()
    for r in X[ok].itertuples():
        dates = own[r.symbol]
        assert r.exit_date == dates[r.pos + int(r.hold_days)]          # hold days are the stock's trading days
        assert r.label_end == dates[min(r.pos + H, len(dates) - 1)]
    timed = X[ok & (X["hold_days"] == H)]
    assert len(timed)
    assert ((timed["exit_date"] - timed["date"]).dt.days >= 34).all()   # 20 trading days + the closed week


def test_trades_that_end_before_the_closure_are_unchanged(kit):
    cols = ["label", "hold_days", "entry", "exit", "ret_net", "r_mult", "exit_date", "fwd_ret"]
    key = ["symbol", "date"]
    a = kit["base"].set_index(key)
    b = kit["shut"].set_index(key)
    early = b.index[(b["label_end"] < WEEK[0]).to_numpy()]
    assert len(early) > 1000
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])


def test_features_just_after_the_closure_are_finite(kit):
    P = kit["shut"]
    first = P[P["date"] == P.loc[P["date"] > WEEK[-1], "date"].min()]
    assert len(first) >= 20
    for c in ("ret_1", "ret_20", "gap_1", "atr", "vol_20", "rsi_14"):
        assert np.isfinite(first[c]).all(), c


def test_ranked_rebalances_count_trading_days_across_the_closure(kit):
    P, m = kit["shut"], kit["m"]
    oos = P.loc[P["date"].between("2016-06-01", "2016-12-30"), ["date", "symbol"]].copy()
    oos["fwd_mid"] = -P.loc[oos.index, "ret_5"]
    s = replace(S, rank_n=3, rank_buffer=1.0)
    eq, tr, st = simulate_ranked(oos, m["prices"], s, every=H)
    cal = pd.DatetimeIndex(sorted(m["prices"]["date"].unique()))
    days = pd.DatetimeIndex(sorted(tr.loc[tr["reason"] == "rebalance", "date"].unique()))
    assert len(days) >= 5 and any((a < WEEK[0]) and (b > WEEK[-1]) for a, b in zip(days[:-1], days[1:]))
    assert set(np.diff(cal.get_indexer(days))) == {H}
    assert eq.notna().all() and not eq.index.isin(WEEK).any()
