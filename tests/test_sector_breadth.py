"""Peer-group relative strength and breadth: correct values and no look-ahead."""
import numpy as np
import pandas as pd
import pytest

from ce.features.sector import (add_breadth_features, add_sector_features, breadth_feature_names,
                                sector_feature_names)
from ce.features.technical import build_features

SEC = sector_feature_names((20, 60))
BR = breadth_feature_names((50, 200))
OPTS = dict(windows=(20, 60), peer_k=4, peer_lookback=120, peer_every=20, peer_pool=20, min_group=3)


def _feats(m, cut=None, source="peers", prices=None):
    p = m["prices"] if prices is None else prices

    def f(df):
        return df if cut is None else df[df["date"] <= cut]
    return build_features(f(p), f(m["index"]), f(m["macro"]), f(m["sectors"]), m["meta"],
                          sector_features=True, breadth_features=True,
                          sector_opts=dict(OPTS, peer_source=source),
                          breadth_opts=dict(mas=(50, 200), pool=20)).set_index(["date", "symbol"])


@pytest.mark.parametrize("source", ["peers", "map"])
def test_changing_future_prices_does_not_change_todays_features(small_market, source):
    m = small_market
    cut = pd.Timestamp("2018-06-29")
    base = _feats(m, source=source)
    # wreck everything after the cut: prices and volumes of every stock
    p = m["prices"].copy()
    later = p["date"] > cut
    rng = np.random.default_rng(1)
    mult = np.exp(rng.normal(0, 0.2, later.sum()))
    for c in ("open", "high", "low", "close"):
        p.loc[later, c] = p.loc[later, c] * mult
    p.loc[later, "volume"] = p.loc[later, "volume"] * rng.uniform(0.1, 10, later.sum())
    other = _feats(m, source=source, prices=p)
    trunc = _feats(m, cut, source=source)
    upto = base.index.get_level_values("date") <= cut
    cols = SEC + BR
    a = base.loc[upto, cols].astype(float)
    for b in (other.loc[a.index, cols].astype(float), trunc.loc[a.index, cols].astype(float)):
        assert ((a.isna() == b.isna()).all()).all()
        assert np.nanmax((a - b).abs().to_numpy()) < 1e-12
    # and the features are actually filled (the test is not passing on all-NaN columns)
    assert a.notna().mean().min() > 0.3, a.notna().mean()
    # changes after the cut do move later features
    assert (base.loc[~upto, "sec_rel_20"] - other.loc[base.index[~upto], "sec_rel_20"]).abs().max() > 1e-6


def _toy(n=400, seed=0):
    """Two groups of 6 stocks each, driven by their own group factor; group B trends up."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    fa = np.cumsum(rng.normal(0, 0.01, n))
    fb = np.cumsum(rng.normal(0.002, 0.01, n))
    for g, fac in (("A", fa), ("B", fb)):
        for i in range(6):
            lc = np.log(100) + fac + np.cumsum(rng.normal(0, 0.003, n))
            rows.append(pd.DataFrame({"date": d, "symbol": f"{g}{i}", "close": np.exp(lc),
                                      "volume": 1e6 * (1 + i), "idx_close": 100.0}))
    return pd.concat(rows, ignore_index=True)


def test_learned_peers_recover_the_groups_and_values_are_right():
    f = _toy()
    out = add_sector_features(f, f, None, windows=(20,), peer_k=5, peer_lookback=120, peer_every=20,
                              peer_pool=12, min_group=3)
    day = f["date"].unique()[300]
    t = out[out["date"] == day].set_index("symbol")
    w = f.pivot(index="date", columns="symbol", values="close")
    r20 = np.log(w).diff(20).loc[day]
    for sym in ("A0", "B3"):
        peers = [s for s in r20.index if s[0] == sym[0] and s != sym]   # with k=5 the peers are the other 5
        assert t.loc[sym, "sec_rel_20"] == pytest.approx(r20[sym] - r20[peers].median())
        assert t.loc[sym, "sec_in_rank_20"] == pytest.approx((r20[peers] < r20[sym]).mean())
    # the group's momentum rank is shared by the group (ties) and ordered by the groups' median return
    ga, gb = t.loc[[f"A{i}" for i in range(6)], "sec_mom_20_xr"], t.loc[[f"B{i}" for i in range(6)], "sec_mom_20_xr"]
    assert ga.nunique() <= 2 and gb.nunique() <= 2
    assert (ga.mean() > gb.mean()) == (r20[[f"A{i}" for i in range(6)]].median()
                                       > r20[[f"B{i}" for i in range(6)]].median())
    # nothing before the first refresh (needs peer_lookback days)
    assert out[out["date"] < f["date"].unique()[120]]["sec_rel_20"].isna().all()


def test_map_mode_uses_the_static_sector_and_skips_unknown():
    f = _toy()
    meta = pd.DataFrame({"symbol": [f"A{i}" for i in range(6)] + [f"B{i}" for i in range(6)],
                         "sector": ["X"] * 6 + ["UNKNOWN"] * 6})
    out = add_sector_features(f, f, meta, windows=(20,), peer_source="map")
    day = f["date"].unique()[300]
    t = out[out["date"] == day].set_index("symbol")
    r20 = np.log(f.pivot(index="date", columns="symbol", values="close")).diff(20).loc[day]
    a = [f"A{i}" for i in range(6)]
    assert t.loc["A2", "sec_rel_20"] == pytest.approx(r20["A2"] - r20[a].median())
    assert t.loc[[f"B{i}" for i in range(6)], "sec_rel_20"].isna().all()


def test_breadth_values():
    f = _toy(n=260)
    out = add_breadth_features(f, f, mas=(50,), ad_window=5, disp_window=20, pool=12)
    w = f.pivot(index="date", columns="symbol", values="close")
    day = w.index[255]
    t = out[out["date"] == day].iloc[0]
    assert t["br_above_50"] == pytest.approx((w.loc[day] > w.rolling(50).mean().loc[day]).mean())
    d1 = np.log(w).diff()
    net = ((d1 > 0).sum(axis=1) - (d1 < 0).sum(axis=1)) / ((d1 != 0) & d1.notna()).sum(axis=1)
    assert t["br_ad"] == pytest.approx(net.iloc[251:256].mean())
    assert t["br_disp"] == pytest.approx(np.log(w).diff(20).loc[day].std())
    assert out.groupby("date")["br_disp"].nunique(dropna=True).max() == 1   # one value per date


def test_breadth_pool_takes_the_most_traded():
    f = _toy(n=260)
    # pool of 6 by traded value: volume grows tenfold with i, so stocks 3..5 of each group
    f["volume"] = 10.0 ** f["symbol"].str[1].astype(int)
    out = add_breadth_features(f, f, mas=(50,), pool=6, min_names=3)
    w = f.pivot(index="date", columns="symbol", values="close")
    day = w.index[255]
    top = [f"{g}{i}" for g in "AB" for i in (3, 4, 5)]
    exp = (w.loc[day, top] > w[top].rolling(50).mean().loc[day]).mean()
    assert out[out["date"] == day]["br_above_50"].iloc[0] == pytest.approx(exp)


def test_flags_off_add_nothing_and_feature_cols_follow_settings(small_market):
    from dataclasses import replace

    from ce.config import SETTINGS
    from ce.features.relative import feature_cols
    from ce.features.technical import FEATURES
    m = small_market
    plain = build_features(m["prices"], m["index"], m["macro"], m["sectors"], m["meta"])
    assert not set(SEC + BR) & set(plain.columns)
    assert not set(SEC + BR) & set(feature_cols(FEATURES, plain, SETTINGS))
    full = _feats(m).reset_index()
    s = replace(SETTINGS, sector_features=True, breadth_features=False)
    cols = feature_cols(FEATURES, full, s)
    assert set(SEC) <= set(cols) and not set(BR) & set(cols)
    s = replace(SETTINGS, sector_features=True, breadth_features=True)
    assert set(SEC + BR) <= set(feature_cols(FEATURES, full, s))
