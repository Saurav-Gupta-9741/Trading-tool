import numpy as np
import pandas as pd

from ce.confidence.checks import required_votes
from ce.confidence.conformal import ProbCalibrator
from ce.confidence.lookalike import LookalikeIndex, emb_cols
from ce.data.clean import detect_corporate_actions
from ce.data.synthetic import make_market
from ce.features.technical import expanding_pct_rank
from ce.learning.decay import DecayState


def test_corporate_actions_found():
    m = make_market(n_stocks=40, seed=11, start="2012-01-01", end="2018-12-31")
    found = detect_corporate_actions(m["prices"])
    planted = m["corp_actions"]
    assert len(planted) > 0
    hit = planted.merge(found, on=["symbol", "ex_date"], how="left", suffixes=("", "_f"))
    assert hit["ratio_f"].notna().mean() >= 0.75
    assert (hit.dropna()["ratio"] == hit.dropna()["ratio_f"]).all()


def test_lookalike_library_only_resolved_rows():
    rng = np.random.default_rng(0)
    n = 400
    d = pd.bdate_range("2015-01-01", periods=n)
    lib = pd.DataFrame(rng.normal(size=(n, len(emb_cols()))), columns=emb_cols())
    lib["date"], lib["label_end"] = d, d + pd.Timedelta(days=28)
    lib["label"], lib["r_mult"] = rng.integers(0, 2, n).astype(float), 0.0
    as_of = d[200]
    idx = LookalikeIndex(k=10).fit(lib, as_of)
    assert idx.n == int((lib["label_end"] < as_of).sum())


def test_vix_percentile_is_expanding():
    s = pd.Series(np.arange(600, dtype=float))
    full = expanding_pct_rank(s)
    part = expanding_pct_rank(s.iloc[:400])
    assert np.allclose(full.iloc[:400].dropna(), part.dropna())


def test_calibrator_monotone_and_bounded():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=3000)
    y = (rng.uniform(size=3000) < p).astype(float)
    c = ProbCalibrator().fit(p, y)
    q = c.transform(np.linspace(0, 1, 11))
    assert np.all(np.diff(q) >= -1e-12) and q.min() >= 0 and q.max() <= 1


def test_calibrator_gives_each_stock_its_own_odds():
    # Smooth (Platt) calibration: different raw scores must give different
    # odds, so live cards don't all show the same number.
    rng = np.random.default_rng(2)
    p = rng.uniform(0.2, 0.45, size=4000)
    y = (rng.uniform(size=4000) < p - 0.03).astype(float)
    c = ProbCalibrator().fit(p, y)
    q = c.transform(np.array([0.28, 0.30, 0.32, 0.34]))
    assert c.fitted
    assert np.all(np.diff(q) > 0)
    assert abs(q.mean() - (0.31 - 0.03)) < 0.03


def test_required_votes_scale_with_active_checks():
    assert required_votes(5 / 6, 6) == 5
    assert required_votes(5 / 6, 4) == 4
    assert required_votes(3 / 6, 4) == 2


def test_decay_drops_only_with_evidence_and_restores():
    st = DecayState(backtest_rate={"paths": 0.45})
    st.evaluate("paths", wins=5, n=20, when="w1")
    assert "paths" not in st.dropped            # n < 30, too little evidence
    st.evaluate("paths", wins=9, n=40, when="w2")  # 22% vs 45%
    assert "paths" in st.dropped
    st.evaluate("paths", wins=19, n=40, when="w3")
    assert "paths" not in st.dropped
