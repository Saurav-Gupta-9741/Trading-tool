"""AUDIT checks that are expected to PASS (suspected issues that turned out fine)."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ce.backtest.portfolio import simulate
from ce.backtest.walkforward import inner_split, walk_forward
from ce.config import SETTINGS
from ce.features.relative import XS_FEATURES
from ce.features.technical import build_features
from ce.learning.tuning import resolved_before


def _feats(m, cut=None):
    def f(df):
        return df if cut is None else df[df["date"] <= cut]
    return build_features(f(m["prices"]), f(m["index"]), f(m["macro"]), f(m["sectors"]), m["meta"])


def test_relative_xs_features_are_point_in_time(small_market):
    """The existing leakage test only covers FEATURES; this covers the new within-date ranks, res_1/res_5, mom_12_1."""
    cut = pd.Timestamp("2018-06-29")
    full = _feats(small_market).set_index(["date", "symbol"])
    trunc = _feats(small_market, cut).set_index(["date", "symbol"])
    common = trunc.index.intersection(full.index)
    cols = [c for c in XS_FEATURES if c in trunc.columns]
    assert len(cols) == len(XS_FEATURES)
    a, b = full.loc[common, cols].astype(float), trunc.loc[common, cols].astype(float)
    assert not (a.isna() != b.isna()).to_numpy().any()
    assert np.nanmax(np.abs(a.to_numpy() - b.to_numpy())) < 1e-9


def test_walk_forward_purge_embargo_and_inner_split():
    td = pd.bdate_range("2012-01-02", "2019-12-31")
    rng = np.random.default_rng(0)
    rows = []
    for i, d in enumerate(td[:-25]):
        for s in range(3):
            le = td[i + int(rng.integers(1, 21))]
            rows.append({"date": d, "symbol": s, "label_end": le})
    df = pd.DataFrame(rows)
    folds = walk_forward(df, 4, 6, 20, td)
    assert folds
    for f in folds:
        tr = df.loc[f.train_idx]
        assert tr["label_end"].max() < f.test_start
        assert td.searchsorted(tr["date"].max()) <= td.searchsorted(f.test_start) - 21
        fit, cal = inner_split(df, f.train_idx, 12, 20, td)
        cs = df.loc[cal, "date"].min()
        assert df.loc[fit, "label_end"].max() < cs
        assert td.searchsorted(df.loc[fit, "date"].max()) <= td.searchsorted(cs) - 20


def test_resolved_before_excludes_unresolved_outcomes():
    td = pd.bdate_range("2020-01-01", periods=100)
    df = pd.DataFrame({"date": td[:80]})
    r = resolved_before(df, td[60], td, 20)
    # a row at t resolves at the close of t+20; it must be strictly before the cutoff day
    assert (td.searchsorted(r["date"]) + 20 < 60).all() and len(r) == 39


def test_portfolio_charges_one_round_trip_per_trade():
    s = replace(SETTINGS, cost_round_trip=0.004)
    D = pd.bdate_range("2021-01-04", periods=10)
    sig = pd.DataFrame([{"symbol": "A", "date": D[0], "entry_date": D[1], "exit_date": D[5], "entry": 100.0,
                         "exit": 100.0, "atr": 10.0, "sector": "X", "vix_pct": 0.5, "level": "HIGH", "prob": 0.7,
                         "label": 0.0}])
    closes = pd.DataFrame(100.0, index=D, columns=["A"])
    eq, tr = simulate(sig, closes, s)
    assert abs(tr["ret_trade"].iat[0] - (0.998 / 1.002 - 1)) < 1e-12      # ~ -0.4%
    assert abs(eq["equity"].iloc[-1] - s.capital - tr["pnl"].iat[0]) < 1e-6
