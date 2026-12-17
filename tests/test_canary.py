"""Leakage canary and positive control (hard rules 1 and 3), run through the full engine.

* In a market with no edge and no drift, the stocks the engine picks must not earn a significant gross return.
* If a feature secretly contains the future, the same measurement must light up. That proves the canary can bark.
* In a market with a planted momentum effect, the engine must rank stocks better than chance (AUC > 0.5).
"""
from dataclasses import replace

import numpy as np
import pytest

from ce.backtest import engine
from ce.config import SETTINGS
from ce.data.store import build_synthetic

pytestmark = pytest.mark.slow
S = replace(SETTINGS, universe_size=30, candidates_per_day=5, train_years_min=3)


def _picked_tstat(res):
    """Excess 20-day return of picked stocks over the same-day average of all stocks (removes the market's own path),
    averaged per day, sampled every 20th day so the windows do not overlap."""
    o = res.oos.copy()
    o["xs"] = o["fwd_ret"] - o.groupby("date")["fwd_ret"].transform("mean")
    hl = o["level"].isin(["HIGH", "LOW"])
    pick = o[hl] if hl.sum() > 50 else o[o["candidate"]]
    daily = pick.groupby("date")["xs"].mean().dropna().iloc[::20]
    t = daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily)))
    print(f"picked n={len(pick)} excess 20d return {pick['xs'].mean():+.4f} t={t:.2f} (non-overlapping days={len(daily)})")
    return t, len(pick)


@pytest.fixture(scope="module")
def null_market():
    return build_synthetic("null", n_stocks=40, seed=5, start="2012-01-02", end="2020-12-31", drift=0.0)


def test_canary_null_market_has_no_edge(null_market):
    res = engine.run(null_market, S)
    t, n = _picked_tstat(res)
    assert n > 100
    assert t < 2.5, f"picked signals earn t={t:.2f} in a market with no edge: look for leakage"


def test_canary_detects_a_planted_leak(null_market):
    panel = engine.build_panel(null_market, S)
    panel["ret_1"] = panel["fwd_ret"].fillna(0) + np.random.default_rng(0).normal(0, 0.02, len(panel))
    res = engine.run(null_market, S, panel=panel)
    t, _ = _picked_tstat(res)
    assert t > 4, f"a leaked future feature should be obvious, got t={t:.2f}"


@pytest.mark.parametrize("xs", [False, True])
def test_positive_control_finds_planted_momentum(xs):
    """With and without the within-day rank features. The rank features dilute a pure own-trend effect (AUC about 0.55
    without them, about 0.53 with them on 80 stocks; on 40 stocks they drop to about 0.51), so the panel has 80 stocks."""
    d = build_synthetic("planted", n_stocks=80, seed=5, start="2012-01-02", end="2020-12-31", momentum_strength=0.15)
    res = engine.run(d, replace(S, universe_size=60, xs_features=xs))
    o = res.oos.dropna(subset=["label", "p_primary"])
    from ce.backtest.report import _auc
    assert _auc(o["p_primary"].to_numpy(), o["label"].to_numpy(float)) > 0.52
