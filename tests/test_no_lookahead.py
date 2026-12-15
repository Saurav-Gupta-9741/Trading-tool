"""Hard rule 1: features at day t must not change when we delete everything after t."""
import numpy as np
import pandas as pd

from ce.data.clean import point_in_time_universe
from ce.features.technical import FEATURES, build_features


def _feats(m, cut=None):
    def f(df):
        return df if cut is None else df[df["date"] <= cut]
    return build_features(f(m["prices"]), f(m["index"]), f(m["macro"]), f(m["sectors"]), m["meta"])


def test_features_do_not_use_future(small_market):
    m = small_market
    cut = pd.Timestamp("2018-06-29")
    full = _feats(m).set_index(["date", "symbol"])
    trunc = _feats(m, cut).set_index(["date", "symbol"])
    common = trunc.index.intersection(full.index)
    a = full.loc[common, FEATURES].astype(float)
    b = trunc.loc[common, FEATURES].astype(float)
    diff = ((a - b).abs() / (a.abs() + 1e-6)).to_numpy()
    nan_mismatch = (a.isna() != b.isna()).to_numpy()
    assert not nan_mismatch.any(), list(a.columns[nan_mismatch.any(0)])
    assert np.nanmax(diff) < 1e-6, a.columns[np.nanargmax(np.nanmax(diff, 0))]


def test_universe_is_point_in_time(small_market):
    p = small_market["prices"]
    cut = pd.Timestamp("2017-12-29")
    u_full = point_in_time_universe(p, 10, 60, 260).set_index(["date", "symbol"])
    u_cut = point_in_time_universe(p[p["date"] <= cut], 10, 60, 260).set_index(["date", "symbol"])
    common = u_cut.index.intersection(u_full.index)
    assert (u_full.loc[common, "in_universe"] == u_cut.loc[common, "in_universe"]).all()


def test_check_would_catch_a_leak(small_market):
    """Meta-test: a feature built with a centred window (uses the future) must fail the same comparison."""
    p = small_market["prices"].sort_values(["symbol", "date"])
    cut = pd.Timestamp("2018-06-29")

    def leaky(df):
        return df.groupby("symbol")["close"].transform(lambda s: s.rolling(11, center=True).mean() / s)

    a = leaky(p)[p["date"] <= cut]
    b = leaky(p[p["date"] <= cut])
    assert ((a - b).abs() > 1e-9).any() or (a.isna() != b.isna()).any()
