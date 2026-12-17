import numpy as np
import pandas as pd

from ce.backtest.ranked import hedged


def _curves(alpha_daily, beta, n=2500, seed=0, noise=0.002):
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0004, 0.01, n)
    r = alpha_daily + beta * m + rng.normal(0, noise, n)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(np.cumprod(1 + r), idx), pd.Series(np.cumprod(1 + m), idx)


def test_pure_beta_portfolio_has_no_hedged_edge():
    eq, b = _curves(0.0, 1.3)
    h = hedged(eq, b)
    assert abs(h["avg_beta"] - 1.3) < 0.1
    assert abs(h["cagr"]) < 0.015 and abs(h["t"]) < 2.5


def test_real_alpha_survives_the_hedge():
    eq, b = _curves(0.0006, 1.3)
    h = hedged(eq, b)
    assert h["cagr"] > 0.08 and h["t"] > 3


def test_beta_uses_only_past_days():
    eq, b = _curves(0.0, 1.0, n=400)
    full = hedged(eq, b)
    cut = hedged(eq.iloc[:300], b.iloc[:300])
    # later days only add hedged days; they never change how many early days could be hedged
    assert full["days"] - cut["days"] == 100
