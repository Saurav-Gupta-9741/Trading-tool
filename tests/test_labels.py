import numpy as np
import pandas as pd

from ce.labels.triple_barrier import breakeven_hit_rate, triple_barrier
from conftest import one_symbol

A = pd.Series(1.0, index=range(60))


def test_entry_is_next_open_and_unresolved_tail_is_nan():
    p = one_symbol()
    p.loc[1, "open"] = 101.0
    out = triple_barrier(p, A, horizon=20, cost=0.0)
    assert out.loc[0, "entry"] == 101.0          # trade at the open of t+1, never the close of t
    assert out["label"].iloc[-20:].isna().all()  # future not known yet -> no label


def test_stop_assumed_first_when_both_touched_same_day():
    p = one_symbol()
    p.loc[3, ["high", "low"]] = [110.0, 90.0]
    out = triple_barrier(p, A, horizon=20, cost=0.0)
    assert out.loc[0, "label"] == 0 and out.loc[0, "exit"] == 99.0


def test_gap_through_target_exits_at_open_not_barrier():
    p = one_symbol()
    p.loc[4, ["open", "high", "low", "close"]] = [105.0, 106.0, 104.0, 105.0]
    out = triple_barrier(p, A, horizon=20, cost=0.0)
    assert out.loc[0, "label"] == 1 and out.loc[0, "exit"] == 105.0


def test_cost_is_charged():
    p = one_symbol()
    a = triple_barrier(p, A, cost=0.0)["ret_net"].iloc[0]
    b = triple_barrier(p, A, cost=0.004)["ret_net"].iloc[0]
    assert np.isclose(a - b, 0.004)


def test_breakeven_about_38pct_for_2_to_1():
    assert 0.33 < breakeven_hit_rate(2, 1) < 0.42
