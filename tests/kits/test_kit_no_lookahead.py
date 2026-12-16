"""Kit 10: no look-ahead under stress. Whatever happens after date t (a crash, scrambled prices, a delisting)
must not change anything the model sees at t; labels may only look ``horizon`` days ahead."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from ce.confidence.lookalike import add_shape
from ce.data.clean import point_in_time_universe
from ce.features.technical import FEATURES, build_features
from kits.scenarios import (KIT_SETTINGS, OHLC, clean, collapse_and_delist, inject_crash, market_dates,
                            raw_market)

S = KIT_SETTINGS
T_IDX = 600


@pytest.fixture(scope="module")
def base():
    m = clean(raw_market())
    return m, market_dates(m)


def _feats(m):
    f = build_features(m["prices"], m["index"], m["macro"], m["sectors"], m["meta"], S.atr_window)
    return add_shape(f).set_index(["date", "symbol"]).sort_index()


def _cols(f):
    return [c for c in FEATURES if c in f.columns] + [c for c in f.columns if c.startswith("shape_")] + ["atr"]


def _assert_same_up_to(a, b, t):
    a = a[a.index.get_level_values("date") <= t]
    b = b[b.index.get_level_values("date") <= t]
    assert a.index.equals(b.index)
    cols = _cols(a)
    x, y = a[cols].astype(float).to_numpy(), b[cols].astype(float).to_numpy()
    assert (np.isnan(x) == np.isnan(y)).all()
    assert np.allclose(np.nan_to_num(x), np.nan_to_num(y), rtol=1e-12, atol=0)


def _scramble_after(m, t, seed=0):
    """Shuffle each stock's bars (and the index / VIX) among the dates after t."""
    rng = np.random.default_rng(seed)
    p = m["prices"].copy()
    for _, idx in p[p["date"] > t].groupby("symbol").groups.items():
        idx = np.asarray(idx)
        perm = rng.permutation(idx)
        p.loc[idx, OHLC + ["volume"]] = p.loc[perm, OHLC + ["volume"]].to_numpy()
    p["traded_value"] = p["close"] * p["volume"]
    out = dict(m, prices=p)
    for k, col in (("index", "close"), ("macro", "vix")):
        x = m[k].copy()
        aft = np.flatnonzero((x["date"] > t).to_numpy())
        x.iloc[aft, x.columns.get_loc(col)] = x[col].to_numpy()[rng.permutation(aft)]
        out[k] = x
    return out


def test_crash_after_t_does_not_change_features_at_t(base):
    m, d = base
    t = d[T_IDX]
    _assert_same_up_to(_feats(m), _feats(inject_crash(m, d[T_IDX + 1])), t)


def test_scrambled_future_does_not_change_features_at_t(base):
    m, d = base
    t = d[T_IDX]
    _assert_same_up_to(_feats(m), _feats(_scramble_after(m, t)), t)


def test_future_delisting_does_not_change_features_or_universe_at_t(base):
    m, d = base
    t = d[T_IDX]
    m2 = collapse_and_delist(m, "STK004", d[T_IDX + 15], days=10, total=0.7)
    _assert_same_up_to(_feats(m), _feats(m2), t)
    u1 = point_in_time_universe(m["prices"], S.universe_size, S.liquidity_window, S.min_history)
    u2 = point_in_time_universe(m2["prices"], S.universe_size, S.liquidity_window, S.min_history)
    k = ["date", "symbol"]
    u1, u2 = u1[u1["date"] <= t].set_index(k).sort_index(), u2[u2["date"] <= t].set_index(k).sort_index()
    assert u1.equals(u2)


def test_labels_look_at_most_horizon_days_ahead(base):
    """A crash starting at day t+1 may change labels of decisions t-19..t, never of decisions before t-19."""
    m, d = base
    p1 = build_panel(m, S).set_index(["date", "symbol"]).sort_index()
    p2 = build_panel(inject_crash(m, d[T_IDX + 1]), S).set_index(["date", "symbol"]).sort_index()
    safe = d[T_IDX + 1 - S.horizon - 1]
    cols = ["label", "r_mult", "ret_net", "fwd_ret", "in_universe"]
    a = p1.loc[p1.index.get_level_values("date") <= safe, cols].astype(float)
    b = p2.loc[p2.index.get_level_values("date") <= safe, cols].astype(float)
    pd.testing.assert_frame_equal(a, b)
    # and the crash really does reach the labels just inside the window
    near = (p1.index.get_level_values("date") > safe) & (p1.index.get_level_values("date") <= d[T_IDX])
    diff = (p1.loc[near, "ret_net"] - p2.loc[near, "ret_net"]).abs()
    assert diff.max() > 0.05
