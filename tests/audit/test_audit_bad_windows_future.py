"""AUDIT (expected to FAIL; low severity): which decision rows are tradable depends on prices after the decision.

drop_bad_windows blanks the label of every row whose t+1..t+20 window (and t-13..t ATR window) holds an overnight jump
> max_gap that is judged a "bad print". The judgement uses closes up to 4 days and volume 1 day AFTER the jump.
run() then keeps only rows with a label, so the out-of-sample set, the daily candidate ranks and the ranked
portfolio's eligible names are filtered on the future. Below, two price paths are identical through day 41; row 30
is kept if the post-jump price holds and dropped if it bounces back.
"""
import numpy as np
import pandas as pd

from ce.backtest.engine import drop_bad_windows


def _prices(revert: bool):
    n = 60
    d = pd.bdate_range("2021-01-04", periods=n)
    c = np.full(n, 100.0)
    c[40:] = 55.0                      # -60% overnight jump at the open of day 40, heavy volume
    if revert:
        c[42:] = 95.0                  # ...that comes back within revert_days
    o = c.copy()
    o[40] = 55.0
    v = np.full(n, 1000.0)
    v[40] = 6000.0
    return pd.DataFrame({"symbol": "X", "date": d, "open": o, "high": np.maximum(o, c) + 0.5,
                         "low": np.minimum(o, c) - 0.5, "close": c, "volume": v})


def test_row_before_jump_is_kept_or_dropped_independent_of_later_prices():
    out = {}
    for rv in (False, True):
        p = _prices(rv)
        labs = p[["symbol", "date"]].assign(label=1.0, r_mult=1.0, ret_net=0.01, fwd_ret=0.01)
        res = drop_bad_windows(p, labs, horizon=20, max_gap=0.35, atr_window=14, revert_days=5, revert_share=0.7,
                               min_volume_mult=1.5)
        out[rv] = res["label"].iat[30]
    assert np.isnan(out[False]) == np.isnan(out[True]), out
