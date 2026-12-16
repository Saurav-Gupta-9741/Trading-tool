"""Kit: circuit-locked days in the triple-barrier labels (setting ``label_lock_aware``). Same lock test as the paper
portfolio: a locked entry day gives no label; an exit on a locked day fills at the next unlocked day's open."""
import numpy as np
import pandas as pd

from ce.config import SETTINGS
from ce.labels.triple_barrier import label_panel, triple_barrier
from kits.scenarios import bars, flat_bars

ATR = 2.0


def _locked_path():
    """100 flat (range +-0.5) for 10 days, 4 days locked limit-down (open = high = low = close), then trading resumes
    with a range; the first unlocked open is 80."""
    c = [100.0] * 10 + [95.0, 90.25, 85.74, 81.45] + [80.5] + [81.0] * 25
    o = [100.0] * 10 + [95.0, 90.25, 85.74, 81.45] + [80.0, 80.5] + [81.0] * 24
    h = [100.5] * 10 + [95.0, 90.25, 85.74, 81.45] + [82.0] * 26
    lo = [99.5] * 10 + [95.0, 90.25, 85.74, 81.45] + [79.0] * 26
    return bars(c, o, h, lo, symbol="LCK")


def _lab(p, on, ended=False):
    return triple_barrier(p, pd.Series(ATR, index=p.index), horizon=20, cost=0.0, ended=ended,
                          lock_frac=1e-4 if on else None)


def test_setting_defaults_off():
    assert SETTINGS.label_lock_aware is False


def test_stop_on_locked_day_fills_at_next_unlocked_open():
    p = _locked_path()
    off, on = _lab(p, False), _lab(p, True)
    # signal at day 1, entry day-2 open 100, stop 98: gapped through at the locked day-10 open
    assert off.loc[1, "exit"] == 95.0 and off.loc[1, "hold_days"] == 9
    assert on.loc[1, "label"] == 0 and on.loc[1, "exit"] == 80.0
    assert on.loc[1, "hold_days"] == 13 and on.loc[1, "exit_date"] == p["date"].iloc[14]
    assert on.loc[1, "r_mult"] < off.loc[1, "r_mult"]           # the lock makes the loss bigger
    assert on.loc[1, "label_end"] >= on.loc[1, "exit_date"]


def test_locked_entry_day_gets_no_label():
    p = _locked_path()
    on, off = _lab(p, True), _lab(p, False)
    for t in range(9, 13):                                          # entry days 10..13 are locked
        assert np.isnan(on.loc[t, "label"]) and np.isnan(on.loc[t, "ret_net"])
        assert np.isfinite(off.loc[t, "label"])
    assert np.isfinite(on.loc[13, "label"])                         # entry day 14 trades again


def test_time_exit_on_locked_day_waits():
    p = flat_bars(40, symbol="T")
    p.loc[21:22, ["open", "high", "low", "close"]] = 101.0          # days 21-22 locked (inside the barriers)
    on = _lab(p, True)
    # signal day 1: horizon ends at the day-21 close (locked) -> filled at the day-23 open (100)
    assert on.loc[1, "hold_days"] == 22 and on.loc[1, "exit"] == 100.0
    assert _lab(p, False).loc[1, "exit"] == 101.0


def test_lock_outlasting_data_is_unresolved_unless_ended():
    p = flat_bars(30, symbol="E")
    p.loc[25:, ["open", "high", "low", "close"]] = 90.0             # locked limit-down to the end of the data
    on = _lab(p, True)
    assert np.isnan(on.loc[5, "label"])                             # stop on day 25 can never fill
    ended = _lab(p, True, ended=True)
    assert ended.loc[5, "label"] == 0 and ended.loc[5, "exit"] == 90.0


def test_unlocked_market_identical_and_off_is_unchanged():
    p = _locked_path()
    q = flat_bars(60, symbol="Q")
    a = pd.Series(ATR, index=q.index)
    pd.testing.assert_frame_equal(triple_barrier(q, a, lock_frac=1e-4), triple_barrier(q, a))
    prices = pd.concat([p, q], ignore_index=True)
    feats = prices[["symbol", "date"]].assign(atr=ATR)
    base = label_panel(prices, feats, 20, 2.0, 1.0, 0.0)
    off = label_panel(prices, feats, 20, 2.0, 1.0, 0.0, lock_aware=False)
    pd.testing.assert_frame_equal(base, off)
    on = label_panel(prices, feats, 20, 2.0, 1.0, 0.0, lock_aware=True)
    qq = lambda d: d[d["symbol"] == "Q"].reset_index(drop=True)
    pd.testing.assert_frame_equal(qq(on), qq(base))
    assert not on[on["symbol"] == "LCK"].equals(base[base["symbol"] == "LCK"])
