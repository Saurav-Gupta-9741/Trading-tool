"""AUDIT (expected to FAIL on current code): portfolio.simulate decides entries at the OPEN of day d using the CLOSE
of day d and exits that happen later on day d.

In simulate(), for each date d it first books exits whose exit_date == d (a time exit fills at the close of d, a stop
somewhere during d), then computes `equity` with closes.at[d, ...] and sizes / admits new entries whose entry_date == d
(filled at the open of d). So (1) a slot and cash freed only at the close of d are reused at that morning's open, and
(2) position size depends on day-d closing prices of other holdings.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from ce.backtest.portfolio import simulate
from ce.config import SETTINGS

D = pd.bdate_range("2021-01-04", periods=12)


def _sig(sym, d_i, e_i, x_i, entry, exit_, atr=10.0, prob=0.7):
    return {"symbol": sym, "date": D[d_i], "entry_date": D[e_i], "exit_date": D[x_i], "entry": entry, "exit": exit_,
            "atr": atr, "sector": sym, "vix_pct": 0.5, "level": "HIGH", "prob": prob, "label": 1.0}


def _closes(c_on_day3=100.0):
    c = pd.DataFrame(100.0, index=D, columns=["A", "B", "C"])
    c.loc[D[3], "C"] = c_on_day3
    return c


def test_size_does_not_depend_on_same_day_close():
    s = replace(SETTINGS, max_positions=8, max_per_sector=8)
    sig = pd.DataFrame([_sig("C", 0, 1, 10, 100.0, 100.0), _sig("B", 2, 3, 8, 100.0, 100.0)])
    _, t1 = simulate(sig, _closes(100.0), s)
    _, t2 = simulate(sig, _closes(300.0), s)   # only C's CLOSE on B's entry day differs
    b1 = t1.loc[t1["symbol"] == "B", "shares"].iat[0]
    b2 = t2.loc[t2["symbol"] == "B", "shares"].iat[0]
    assert b1 == b2, (b1, b2)


def test_slot_freed_at_close_is_not_reused_at_that_mornings_open():
    s = replace(SETTINGS, max_positions=1, max_per_sector=8)
    # A exits on day 3 (time exit = close of day 3); B wants to enter at the OPEN of day 3
    sig = pd.DataFrame([_sig("A", 0, 1, 3, 100.0, 120.0, prob=0.9), _sig("B", 2, 3, 8, 100.0, 100.0)])
    _, tr = simulate(sig, _closes(), s)
    assert "B" not in set(tr["symbol"]), "B entered at the open while the only slot was still held until the close"
