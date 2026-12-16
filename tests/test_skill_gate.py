import numpy as np

from ce.learning.tuning import ranking_skill


def test_real_ranking_opens_the_gate():
    rng = np.random.default_rng(0)
    score = rng.uniform(size=2000)
    label = (rng.uniform(size=2000) < 0.2 + 0.3 * score).astype(float)
    sk = ranking_skill(score, label, "t", 300)
    assert sk.ok and sk.auc > 0.55 and sk.lcb > 0.5


def test_coin_flip_keeps_it_shut():
    rng = np.random.default_rng(1)
    sk = ranking_skill(rng.uniform(size=2000), (rng.uniform(size=2000) < 0.35).astype(float), "t", 300)
    assert not sk.ok


def test_backwards_ranking_keeps_it_shut():
    rng = np.random.default_rng(2)
    score = rng.uniform(size=2000)
    label = (rng.uniform(size=2000) < 0.5 - 0.3 * score).astype(float)
    sk = ranking_skill(score, label, "t", 300)
    assert sk.auc < 0.5 and not sk.ok


def test_too_little_history_keeps_it_shut():
    sk = ranking_skill(np.linspace(0, 1, 50), np.r_[np.zeros(25), np.ones(25)], "t", 300)
    assert sk.auc is None and not sk.ok
