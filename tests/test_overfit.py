import numpy as np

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
