import numpy as np
import pytest
from scipy.stats import norm

from ce.backtest.overfit import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe


def test_luck_bar_grows_with_the_number_of_trials():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert 0 < expected_max_sharpe(10, 0.01) < expected_max_sharpe(100, 0.01)


def test_best_of_many_noise_versions_is_not_called_skill():
    rng = np.random.default_rng(1)
    trials = [rng.normal(0, 0.05, 130) for _ in range(30)]
    srs = [t.mean() / t.std(ddof=1) for t in trials]
    best = trials[int(np.argmax(srs))]
    d = deflated_sharpe(best, srs)
    assert d["plain_sharpe_prob"] > d["deflated_sharpe"]
    assert d["deflated_sharpe"] < 0.95


def test_real_edge_passes():
    rng = np.random.default_rng(2)
    good = rng.normal(0.03, 0.05, 130)
    srs = [0.6] + list(rng.normal(0, 0.08, 9))
    assert deflated_sharpe(good, srs)["deflated_sharpe"] > 0.95
    assert probabilistic_sharpe(good) > 0.99


def test_luck_bar_matches_the_simulated_best_of_n_noise_sharpes():
    """The luck bar is the expected maximum of N Sharpe ratios drawn with the trials' variance (Bailey and Lopez de
    Prado's formula): it must match a direct simulation, and scale with the square root of that variance."""
    rng = np.random.default_rng(0)
    for n in (10, 50, 200):
        mc = rng.normal(0, 0.1, (20000, n)).max(1).mean()
        assert expected_max_sharpe(n, 0.01) == pytest.approx(mc, rel=0.04)
    assert expected_max_sharpe(50, 0.04) == pytest.approx(2 * expected_max_sharpe(50, 0.01), rel=1e-12)


def _false_pass_rate(draw, bar, sims=2000, psr=probabilistic_sharpe):
    return float(np.mean([psr(draw(), bar) > 0.95 for _ in range(sims)]))


def test_probabilistic_sharpe_is_calibrated_and_corrects_for_negative_skew():
    """When the true per-period Sharpe ratio equals the bar, PSR > 0.95 must happen about 5% of the time. Negatively
    skewed returns (small gains, rare big losses) fool the plain normal formula far more often; the skew term in the
    denominator must take most of that back."""
    rng = np.random.default_rng(3)
    sr, n = 0.25, 120
    assert 0.02 < _false_pass_rate(lambda: rng.normal(sr, 1.0, n), sr) < 0.08

    s2 = 0.75 ** 2
    def neg_skew():                                     # mean 0, sd 1, skew about -2.6
        z = np.exp(rng.normal(0, 0.75, n))
        return sr - (z - np.exp(s2 / 2)) / np.sqrt((np.exp(s2) - 1) * np.exp(s2))

    def plain(x, bar):                                  # the same test with skew and tails ignored
        x = np.asarray(x, float)
        return float(norm.cdf((x.mean() / x.std(ddof=1) - bar) * np.sqrt(len(x) - 1)))

    with_skew = _false_pass_rate(neg_skew, sr)
    without = _false_pass_rate(neg_skew, sr, psr=plain)
    assert with_skew < 0.12 and with_skew < 0.7 * without


def test_deflated_sharpe_with_one_trial_is_the_plain_probability():
    r = np.random.default_rng(4).normal(0.02, 0.05, 200)
    d = deflated_sharpe(r, [r.mean() / r.std(ddof=1)])
    assert d["luck_bar_per_period"] == 0.0 and d["deflated_sharpe"] == d["plain_sharpe_prob"]
