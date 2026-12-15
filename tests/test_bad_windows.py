import numpy as np
import pandas as pd

from ce.backtest.engine import drop_bad_windows


def test_trades_across_an_unexplained_jump_are_not_scored():
    d = pd.bdate_range("2024-01-01", periods=40)
    close = np.full(40, 100.0)
    close[25:] = 50.0                      # a missed 2:1 split on day 25
    p = pd.DataFrame({"symbol": "X", "date": d, "open": close, "close": close})
    labs = pd.DataFrame({"symbol": "X", "date": d, "label": 1.0, "r_mult": 1.0, "ret_net": 0.0, "fwd_ret": 0.0})
    out = drop_bad_windows(p, labs, horizon=5, max_gap=0.35)
    bad = out["label"].isna().to_numpy()
    # decisions on days 20..24 would hold across day 25; day 25 itself and later are fine
    assert bad[20:25].all() and not bad[:20].any() and not bad[25:].any()
