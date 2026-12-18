"""Other targets and horizons: the cross-sectional rank target (train_target="xs_rank") and longer horizons.

Checks: the target uses future prices only as the target and only up to t+horizon; it ignores the day's common move;
it is volatility-normalised; the purge and embargo widen with the horizon; the engine trains a regressor and ranks the
portfolio by its score, with every training row's label window ending before the test block.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.walkforward import effective_embargo, walk_forward
from ce.config import SETTINGS
from ce.features.relative import fit_primary, is_regression, train_target, xs_rank_target
from ce.labels.triple_barrier import triple_barrier
from ce.models import lgbm


def _walk(n=400, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    o = c * np.exp(rng.normal(0, 0.003, n))
    hi, lo = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": o, "high": hi, "low": lo, "close": c})


def test_xs_rank_is_within_day_and_ignores_the_days_common_move():
    df = pd.DataFrame({"date": ["d1"] * 4 + ["d2"] * 4, "fwd_ret": [0.02, -0.01, 0.05, 0.0, 0.1, 0.2, -0.1, 0.0],
                       "atr_pct": [0.02] * 8, "label": [0] * 8})
    y = xs_rank_target(df, 20)
    assert list(y[:4]) == [0.75, 0.25, 1.0, 0.5]
    # add the same normalised move to every stock on d2 (a market rally): ranks unchanged
    shifted = df.copy()
    shifted.loc[4:, "fwd_ret"] += 0.3
    pd.testing.assert_series_equal(xs_rank_target(shifted, 20), y)


def test_xs_rank_is_volatility_normalised():
    # the volatile stock made more in raw terms but less per unit of its own risk: it ranks lower
    df = pd.DataFrame({"date": ["d"] * 2, "fwd_ret": [0.06, 0.03], "atr_pct": [0.06, 0.01]})
    y = xs_rank_target(df, 20)
    assert y.iloc[0] < y.iloc[1]


def test_xs_rank_missing_inputs_give_no_target():
    df = pd.DataFrame({"date": ["d"] * 3, "fwd_ret": [0.01, np.nan, 0.02], "atr_pct": [0.02, 0.02, 0.0]})
    y = xs_rank_target(df, 20)
    assert np.isfinite(y.iloc[0]) and y.iloc[1:].isna().all()
    s = replace(SETTINGS, train_target="xs_rank")
    assert is_regression(s) and not is_regression(SETTINGS)
    assert train_target(df, s).equals(y)


@pytest.mark.parametrize("h", [20, 60])
def test_labels_use_no_price_after_the_horizon(h):
    p = _walk()
    a = pd.Series(p["close"] * 0.015)
    base = triple_barrier(p, a, horizon=h)
    t = 100
    bumped = p.copy()
    bumped.loc[t + h + 1:, ["open", "high", "low", "close"]] *= 1.7   # change every price after t+horizon
    after = triple_barrier(bumped, a, horizon=h)
    cols = ["label", "ret_net", "r_mult", "fwd_ret", "hold_days"]
    pd.testing.assert_frame_equal(base.loc[:t, cols], after.loc[:t, cols])
    # the information end used for purging is exactly t+horizon
    assert base.loc[t, "label_end"] == p.loc[t + h, "date"]
    assert base.loc[t, "hold_days"] <= h
    # and the forward return really reaches t+horizon (a change AT t+horizon moves it)
    at = p.copy()
    at.loc[t + h, "close"] *= 1.1
    assert triple_barrier(at, a, horizon=h).loc[t, "fwd_ret"] != base.loc[t, "fwd_ret"]


def _wf_panel(h):
    d = pd.bdate_range("2012-01-02", "2020-12-31")
    df = pd.DataFrame({"date": np.repeat(d, 3)})
    pos = np.repeat(np.arange(len(d)), 3)
    df["label_end"] = d[np.minimum(pos + h, len(d) - 1)]
    return df, d


def test_embargo_and_purge_widen_with_the_horizon():
    assert effective_embargo(20, 20) == 20 and effective_embargo(20, 60) == 60 and effective_embargo(30, 20) == 30
    df, d = _wf_panel(60)
    folds = walk_forward(df, 4, 6, effective_embargo(SETTINGS.embargo_days, 60), d)
    assert folds
    for f in folds:
        tr, te = df.loc[f.train_idx], df.loc[f.test_idx]
        assert tr["label_end"].max() < te["date"].min()          # purge: every 60-day window ends before the test
        assert d.searchsorted(te["date"].min()) - d.searchsorted(tr["date"].max()) >= 60


def test_primary_regressor_scores_in_unit_interval():
    rng = np.random.default_rng(1)
    n = 3000
    df = pd.DataFrame({"date": np.repeat(np.arange(30), 100), "x": rng.normal(size=n), "atr_pct": 0.02,
                       "label": rng.integers(0, 2, n)})
    df["fwd_ret"] = 0.01 * df["x"] + rng.normal(0, 0.02, n)
    df.loc[:5, "fwd_ret"] = np.nan                                  # unknown targets are left out of training
    m = fit_primary(df[["x"]], df, replace(SETTINGS, train_target="xs_rank"))
    p = lgbm.predict(m, df[["x"]])
    assert ((p > 0) & (p < 1)).all()
    assert np.corrcoef(p, df["x"])[0, 1] > 0.5


@pytest.mark.slow
def test_engine_xs_rank_long_horizon(small_market, monkeypatch):
    from ce.backtest import engine

    seen = {}
    real_wf = engine.walk_forward

    def spy(df, ty, tm, emb, td):
        seen["emb"] = emb
        return real_wf(df, ty, tm, emb, td)

    monkeypatch.setattr(engine, "walk_forward", spy)
    s = replace(SETTINGS, universe_size=20, candidates_per_day=5, train_years_min=3, train_target="xs_rank",
                horizon=40, rank_every=40)
    panel = engine.build_panel(small_market, s)
    res = engine.run(small_market, s, panel=panel, max_folds=1)
    assert seen["emb"] == 40
    o = res.oos
    assert len(o) and "rank_score" in o and np.allclose(o["rank_score"], o["p_primary"])
    assert o["p_primary"].between(0, 1).all()
