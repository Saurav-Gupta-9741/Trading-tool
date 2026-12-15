import numpy as np
import pandas as pd

from ce.config import Settings
from ce.learning.tuning import lcb, resolved_before, tune


def _pool(n=600, seed=0):
    rng = np.random.default_rng(seed)
    prob = rng.uniform(0.2, 0.6, n)
    agree = rng.integers(0, 5, n)
    # only high prob AND >=3 agreeing checks pay off
    good = (prob >= 0.45) & (agree >= 3)
    r = np.where(good, rng.normal(0.6, 1.0, n), rng.normal(-0.3, 1.0, n))
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "prob": prob, "agree": agree,
                         "n_active": 4, "candidate": True, "r_mult": r, "label": (r > 0).astype(int)})


def test_tune_finds_the_paying_rule():
    s = Settings()
    rules = tune(_pool(), be=0.34, s=s)
    assert rules.source == "learned"
    assert rules.margin >= 0.06            # needs prob well above break-even
    assert rules.high_frac >= 0.5          # needs agreement
    assert rules.high_lcb > 0


def test_tune_falls_back_without_history():
    s = Settings()
    r = tune(_pool(10), be=0.34, s=s)
    assert r.source.startswith("settings")
    assert r.high_frac == s.high_frac and r.low_frac == s.low_frac


def test_resolved_before_drops_unresolved_tail():
    tdays = pd.bdate_range("2021-01-01", periods=100)
    df = pd.DataFrame({"date": tdays[:80]})
    out = resolved_before(df, tdays[60], tdays, horizon=20)
    # entry t+1 plus 20 days must finish before day 60
    assert out["date"].max() < tdays[60 - 21]
    assert len(out) == 39


def test_lcb_penalises_small_samples():
    assert lcb(np.array([1.0, 1.2])) < lcb(np.full(200, 1.0) + np.linspace(0, 0.2, 200))


def test_recalibrator_maps_overconfident_odds_to_the_real_record():
    from ce.learning.tuning import Recalibrator

    rng = np.random.default_rng(1)
    raw = rng.uniform(0.2, 0.6, 5000)
    y = (rng.uniform(size=5000) < 0.3 + 0.2 * (raw - 0.4)).astype(float)   # truth is much flatter than raw odds
    rc = Recalibrator(1000).fit(raw, y)
    out = rc.transform(np.array([0.21, 0.59]))
    assert 0.2 < out[0] < out[1] < 0.45


def test_recalibrator_waits_for_enough_history():
    from ce.learning.tuning import Recalibrator

    rc = Recalibrator(1000).fit(np.array([0.3, 0.4]), np.array([0.0, 1.0]))
    assert rc.cal is None and rc.transform(np.array([0.3]))[0] == 0.3


def test_regime_rule_can_be_learned():
    from dataclasses import replace

    s = replace(Settings(), tune_regimes=("any", "calm", "stressed", "uptrend", "downtrend"))
    p = _pool(3000, seed=3)
    p["vix_pct"] = np.random.default_rng(4).uniform(0, 1, len(p))
    p["idx_above_ma200"] = 1
    stressed = p["vix_pct"] > 0.8
    p.loc[stressed, "r_mult"] += 1.5          # setups only pay in stressed markets
    p.loc[~stressed, "r_mult"] -= 1.0
    p["prob_raw"] = p["prob"]
    rules = tune(p, be=0.34, s=s)
    assert rules.regime == "stressed"
