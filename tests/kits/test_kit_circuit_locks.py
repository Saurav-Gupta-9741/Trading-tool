"""Kit: circuit-locked days in the paper portfolio. A locked day (high == low, or a range under a tiny fraction of
price) cannot be traded: exits wait for the next unlocked day's open, and entries on a locked day are skipped."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.portfolio import LOCK_RANGE_FRAC, locked_days, simulate
from kits.scenarios import KIT_SETTINGS, bars

S = KIT_SETTINGS


def _locked_path():
    """100 flat for 10 days, then 4 days locked limit-down (5% a day, open = high = low = close), then trading resumes
    with a range; the first unlocked open is 80."""
    c = [100.0] * 10 + [95.0, 90.25, 85.74, 81.45] + [80.5, 81.0, 81.0, 81.0, 81.0, 81.0]
    o = [100.0] * 10 + [95.0, 90.25, 85.74, 81.45] + [80.0, 80.5, 81.0, 81.0, 81.0, 81.0]
    h = [100.5] * 10 + [95.0, 90.25, 85.74, 81.45] + [82.0] * 6
    lo = [99.5] * 10 + [95.0, 90.25, 85.74, 81.45] + [79.0] * 6
    return bars(c, o, h, lo, symbol="LCK")


def _signal(p, entry_i, exit_i, exit_price):
    d = p["date"].to_numpy()
    return pd.DataFrame({"symbol": ["LCK"], "date": [d[entry_i - 1]], "level": ["HIGH"], "prob": [0.7],
                         "entry_date": [d[entry_i]], "exit_date": [d[exit_i]], "entry": [float(p["open"].iloc[entry_i])],
                         "exit": [exit_price], "atr": [2.0], "sector": ["S"], "vix_pct": [0.5], "label": [0]})


def _closes(p):
    return p.pivot(index="date", columns="symbol", values="close")


def test_lock_detection_reads_prices_not_circuit_bands():
    p = _locked_path()
    lk = locked_days(p)["LCK"].to_numpy()
    assert lk[10:14].all() and not lk[:10].any() and not lk[14:].any()
    # a tiny but non-zero range below the tolerance still counts as locked
    q = bars([100.0], [100.0], [100.0 + 0.5 * LOCK_RANGE_FRAC * 100], [100.0], symbol="Q")
    assert locked_days(q)["Q"].iloc[0]


def test_stop_on_locked_day_waits_for_next_unlocked_open():
    p = _locked_path()
    sig = _signal(p, entry_i=2, exit_i=10, exit_price=95.0)      # label says: stopped at the day-10 open (locked)
    _, naive = simulate(sig, _closes(p), S)
    _, t = simulate(sig, _closes(p), S, prices=p)
    assert naive["exit"].iloc[0] == 95.0
    assert t["exit"].iloc[0] == 80.0                              # first unlocked day's open
    assert t["exit_date"].iloc[0] == p["date"].iloc[14]
    assert t["exit_delay_days"].iloc[0] == 4 and not t["exit_unfilled"].iloc[0]
    assert t["pnl"].iloc[0] < naive["pnl"].iloc[0]                # the lock makes the loss bigger, not smaller


def test_exit_on_unlocked_day_is_unchanged():
    p = _locked_path()
    sig = _signal(p, entry_i=2, exit_i=8, exit_price=100.0)
    _, naive = simulate(sig, _closes(p), S)
    _, t = simulate(sig, _closes(p), S, prices=p)
    assert t["exit"].iloc[0] == naive["exit"].iloc[0] == 100.0
    assert t["exit_delay_days"].iloc[0] == 0
    assert t["pnl"].iloc[0] == pytest.approx(naive["pnl"].iloc[0])


def test_entry_on_locked_day_is_skipped():
    p = _locked_path()
    sig = _signal(p, entry_i=11, exit_i=16, exit_price=81.0)
    _, naive = simulate(sig, _closes(p), S)
    eq, t = simulate(sig, _closes(p), S, prices=p)
    assert len(naive) == 1
    assert t.empty and eq["open_positions"].max() == 0
    assert eq["equity"].iloc[-1] == pytest.approx(S.capital)


def test_lock_lasting_past_the_data_closes_at_last_close():
    c = [100.0] * 5 + [95.0, 90.25, 85.74]
    p = bars(c, c, [x + 0.5 for x in c[:5]] + c[5:], [x - 0.5 for x in c[:5]] + c[5:], symbol="LCK")
    sig = _signal(p, entry_i=1, exit_i=5, exit_price=95.0)
    eq, t = simulate(sig, _closes(p), S, prices=p)
    assert t["exit_unfilled"].iloc[0] and t["exit"].iloc[0] == pytest.approx(85.74)
    assert np.isfinite(eq["equity"]).all() and eq["open_positions"].iloc[-1] == 0


def test_tolerance_comes_from_settings_when_present():
    p = _locked_path()
    p.loc[p.index[10], "high"] += 0.5                             # day 10 now has a 0.5 range (~0.5% of price)
    sig = _signal(p, entry_i=2, exit_i=10, exit_price=95.0)
    _, t = simulate(sig, _closes(p), S, prices=p)
    assert t["exit"].iloc[0] == 95.0                              # default tolerance: day 10 tradable
    s = type("S", (), {**{k: getattr(S, k) for k in S.__dataclass_fields__}, "lock_range_frac": 0.006})()
    _, t2 = simulate(sig, _closes(p), s, prices=p)
    assert t2["exit"].iloc[0] == 80.0                             # 0.6% tolerance: day 10 counts as locked
