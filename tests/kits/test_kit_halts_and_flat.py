"""Kits 6 and 7: trading halts (missing days) and circuit-locked / frozen prices (open = high = low = close)."""
import numpy as np
import pytest

from ce.backtest.engine import build_panel
from kits.scenarios import (KIT_SETTINGS, clean, freeze, halt, market_dates, numeric_inf_cols, overnight_gaps,
                            raw_market)

S = KIT_SETTINGS
HALT_SYM, HALT_AT, HALT_N = "STK009", 400, 15
FLAT_SYM, FLAT_AT, FLAT_N = "STK010", 450, 40
LOCK_SYM, LOCK_AT, LOCK_N = "STK012", 500, 8


@pytest.fixture(scope="module")
def stressed():
    m = clean(raw_market())
    d = market_dates(m)
    m = halt(m, HALT_SYM, d[HALT_AT], HALT_N)
    m = freeze(m, FLAT_SYM, d[FLAT_AT], FLAT_N)                              # suspended price, no movement
    m = freeze(m, LOCK_SYM, d[LOCK_AT], LOCK_N, daily_move=np.log(0.95))     # locked at the 5% lower circuit
    return {"m": m, "d": d, "panel": build_panel(m, S)}


def _sym(panel, sym):
    return panel[panel["symbol"] == sym].sort_values("date").reset_index(drop=True)


def test_no_infinities_anywhere(stressed):
    assert numeric_inf_cols(stressed["panel"]) == []
    r = stressed["panel"]["r_mult"].dropna()
    assert r.abs().max() < 50


# ---------------------------------------------------------------- halts
def test_halted_days_are_missing_and_features_finite(stressed):
    g, d = _sym(stressed["panel"], HALT_SYM), stressed["d"]
    assert not g["date"].isin(d[HALT_AT:HALT_AT + HALT_N]).any()
    reopen = g.index[g["date"] == d[HALT_AT + HALT_N]][0]
    around = g.iloc[reopen - 30: reopen + 30]
    for c in ("atr", "atr_pct", "vol_20", "ret_20", "gap_1", "rsi_14"):
        assert around[c].notna().all() and np.isfinite(around[c]).all(), c


def test_labels_around_a_halt_resolve(stressed):
    g, d = _sym(stressed["panel"], HALT_SYM), stressed["d"]
    gap = overnight_gaps(stressed["m"]["prices"], HALT_SYM)[d[HALT_AT + HALT_N]]
    assert abs(gap) < S.max_overnight_gap          # precondition: the reopening move is a real, plausible one
    reopen = g.index[g["date"] == d[HALT_AT + HALT_N]][0]
    around = g.iloc[reopen - S.horizon: reopen + S.horizon]
    assert around["label"].notna().all()
    # the decision just before the halt is filled at the reopening price, after the halt
    last_before = g.iloc[reopen - 1]
    assert last_before["entry_date"] == d[HALT_AT + HALT_N]
    assert (around["hold_days"] <= S.horizon).all()


# ---------------------------------------------------------------- frozen / circuit-locked
def test_frozen_price_drives_atr_to_zero_and_skips_those_labels(stressed):
    g, d = _sym(stressed["panel"], FLAT_SYM), stressed["d"]
    frozen = g[g["date"].isin(d[FLAT_AT + S.atr_window: FLAT_AT + FLAT_N])]
    assert len(frozen) == FLAT_N - S.atr_window
    assert (frozen["atr"] == 0).all() and (frozen["atr_pct"] == 0).all()
    assert frozen["label"].isna().all() and frozen["r_mult"].isna().all()   # no 0-ATR barriers, no x/0
    assert (frozen["vol_20"].iloc[S.atr_window:] == 0).all()
    # decisions made before the freeze, with a real ATR, still resolve
    pre = g[g["date"].isin(d[FLAT_AT - 10: FLAT_AT])]
    assert pre["label"].notna().all()


def test_lower_circuit_lock_scores_trades_as_gap_through_stops(stressed):
    g, d = _sym(stressed["panel"], LOCK_SYM), stressed["d"]
    pre = g[g["date"].isin(d[LOCK_AT - 3: LOCK_AT - 1])]
    assert (pre["label"] == 0).all()
    assert (pre["r_mult"] < -1).all() and np.isfinite(pre["r_mult"]).all()
    locked = g[g["date"].isin(d[LOCK_AT: LOCK_AT + LOCK_N])]
    assert (locked["atr"] > 0).all()   # a moving lock still has true range (close-to-close), unlike a freeze
