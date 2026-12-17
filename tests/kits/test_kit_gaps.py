"""Kit 1: overnight gaps and same-day double touches in the triple-barrier label.

Quiet stock at 100 (range +-0.5), ATR 1, so entry 100, stop 99, target 102 unless a test moves the open.
"""
import numpy as np
import pandas as pd
import pytest

from ce.labels.triple_barrier import triple_barrier
from kits.scenarios import flat_bars

A = pd.Series(1.0, index=range(60))
COST = 0.004


def _set(p, i, o, h, lo, c):
    p.loc[i, ["open", "high", "low", "close"]] = [o, h, lo, c]


def test_gap_down_through_stop_exits_at_that_open_and_loses_more_than_1R():
    p = flat_bars(60)
    _set(p, 4, 95.0, 95.5, 94.5, 95.0)
    r = triple_barrier(p, A, horizon=20, cost=COST).loc[0]
    assert r["label"] == 0 and r["exit"] == 95.0 and r["hold_days"] == 4
    assert r["ret_net"] == pytest.approx(95 * (1 - COST / 2) / 100 - 1 - COST / 2)
    # loss is the full gap plus the round-trip cost, in units of the 1-ATR stop
    assert r["r_mult"] == pytest.approx((95 * (1 - COST / 2) - 100 * (1 + COST / 2)) / 1.0)
    assert r["r_mult"] < -1


def test_gap_up_through_target_exits_at_open_net_of_cost():
    p = flat_bars(60)
    _set(p, 6, 105.0, 105.5, 104.5, 105.0)
    r = triple_barrier(p, A, horizon=20, cost=COST).loc[0]
    assert r["label"] == 1 and r["exit"] == 105.0 and r["hold_days"] == 6
    assert r["r_mult"] == pytest.approx(105 * (1 - COST / 2) - 100 * (1 + COST / 2))


def test_gap_on_entry_day_is_the_entry_not_a_stop():
    """The decision is made at the close of t (100); the stock opens 10% lower next day. The trade is entered at that
    open and its barriers are measured from the entry, not from the decision-day close."""
    p = flat_bars(60, price=90.0)
    _set(p, 0, 100.0, 100.5, 99.5, 100.0)
    r = triple_barrier(p, A, horizon=20, cost=COST).loc[0]
    assert r["entry"] == 90.0
    assert r["label"] == 0 and r["hold_days"] == 20 and r["exit"] == 90.0  # time exit, not a stop at the gap
    assert r["r_mult"] == pytest.approx(-COST * 90)


def test_gap_below_stop_then_rally_above_target_same_day_is_a_stop_at_the_open():
    p = flat_bars(60)
    _set(p, 4, 98.5, 103.0, 98.0, 102.5)  # opens under the stop, trades through the target later
    r = triple_barrier(p, A, horizon=20, cost=COST).loc[0]
    assert r["label"] == 0 and r["exit"] == 98.5


def test_both_barriers_on_entry_day_counts_as_stop():
    p = flat_bars(60)
    _set(p, 1, 100.0, 102.5, 98.5, 101.0)
    r = triple_barrier(p, A, horizon=20, cost=COST).loc[0]
    assert r["label"] == 0 and r["exit"] == 99.0 and r["hold_days"] == 1
    assert r["r_mult"] == pytest.approx(99 * (1 - COST / 2) - 100 * (1 + COST / 2))


def test_gap_labels_are_finite_and_bounded_by_the_gap():
    """A run of random gaps: every resolved trade's exit lies inside the day's traded range or at an open."""
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    o = np.r_[100, c[:-1]] * np.exp(rng.normal(0, 0.03, 200))
    h = np.maximum(o, c) * 1.005
    lo = np.minimum(o, c) * 0.995
    from kits.scenarios import bars
    p = bars(c, o, h, lo)
    a = pd.Series(np.full(200, 2.0))
    out = triple_barrier(p, a, horizon=20, cost=COST)
    res = out.dropna(subset=["label"])
    assert len(res) == 200 - 20
    ex_idx = res.index + res["hold_days"].astype(int)
    lo_ok = res["exit"].to_numpy() >= p.loc[ex_idx, "low"].to_numpy() - 1e-9
    hi_ok = res["exit"].to_numpy() <= p.loc[ex_idx, "high"].to_numpy() + 1e-9
    assert (lo_ok & hi_ok).all()
    assert np.isfinite(res[["ret_net", "r_mult"]].to_numpy()).all()
