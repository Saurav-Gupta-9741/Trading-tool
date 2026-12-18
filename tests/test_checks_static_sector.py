"""The static sector map (today's index members) must not reach the cross-market check unless
``static_sector_feature`` is on: whether a stock has rs_sector_60 at all tells which stocks later made the index."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ce.config import SETTINGS
from ce.confidence import checks as ck


def _frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "date": np.repeat(pd.bdate_range("2020-01-01", periods=n // 20), 20)[:n],
        "symbol": np.tile([f"S{i}" for i in range(20)], n // 20)[:n],
        "idx_above_ma200": rng.integers(0, 2, n).astype(float), "idx_ret_20": rng.normal(0, 0.05, n),
        "rs_index_60": rng.normal(0, 0.1, n), "vix_pct": rng.uniform(0, 1, n),
        "deliv_z": rng.normal(size=n), "volume_z": rng.normal(size=n), "ret_1": rng.normal(0, 0.02, n),
        "ret_5": rng.normal(0, 0.04, n), "candidate": True, "p_paths": 0.4, "la_win": 0.4})
    # the static map: a sector strength only for "members", here with the opposite sign of the index strength
    member = rng.uniform(size=n) < 0.6
    d["rs_sector_60"] = np.where(member, -d["rs_index_60"], np.nan)
    # outcome that depends on membership (what a look-ahead map would let a model pick up)
    d["label"] = (rng.uniform(size=n) < np.where(member, 0.6, 0.2)).astype(float)
    return d


def test_rule_check_ignores_static_sector_by_default():
    d = _frame()
    s = replace(SETTINGS, learned_checks=False, static_sector_feature=False)
    off, _ = ck.apply_votes(d, {"paths": 0.4, "lookalike": 0.4}, s)
    blank, _ = ck.apply_votes(d.assign(rs_sector_60=np.nan), {"paths": 0.4, "lookalike": 0.4}, s)
    assert np.array_equal(off["s_cross_market"].to_numpy(), blank["s_cross_market"].to_numpy())
    on, _ = ck.apply_votes(d, {"paths": 0.4, "lookalike": 0.4}, replace(s, static_sector_feature=True))
    assert not np.array_equal(on["s_cross_market"].to_numpy(), blank["s_cross_market"].to_numpy())


def test_learned_cross_market_ignores_static_sector_by_default():
    d = _frame()
    s = replace(SETTINGS, learned_checks=True, static_sector_feature=False)
    sp = ck.fit_specialists(d, s)["cross_market"]
    sp_blank = ck.fit_specialists(d.assign(rs_sector_60=np.nan), s)["cross_market"]
    assert np.allclose(sp.predict(d), sp_blank.predict(d.assign(rs_sector_60=np.nan)))
    assert np.allclose(sp.predict(d), sp.predict(d.assign(rs_sector_60=np.nan)))
