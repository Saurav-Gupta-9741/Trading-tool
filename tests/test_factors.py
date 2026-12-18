"""Price-only factors: values match a direct computation, no look-ahead, and the multi-column rank blend."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.ranked import parse_blend, simulate_ranked
from ce.config import SETTINGS
from ce.features.factors import FACTOR_COLS, add_price_factors, price_factors


def _panel(n_days=400, syms=("A", "B", "C"), seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n_days)
    m = rng.normal(0, 0.01, n_days)
    ix = pd.DataFrame({"date": days, "close": 100 * np.exp(np.cumsum(m))})
    rows = []
    for k, sy in enumerate(syms):
        r = (0.5 + k * 0.5) * m + rng.normal(0, 0.01 * (k + 1), n_days)
        c = 50 * np.exp(np.cumsum(r))
        tv = rng.uniform(1e6, 5e6, n_days) * (k + 1)
        rows.append(pd.DataFrame({"symbol": sy, "date": days, "open": c, "high": c, "low": c, "close": c,
                                  "volume": tv / c, "traded_value": tv}))
    return pd.concat(rows, ignore_index=True), ix


def test_factors_match_direct_computation():
    px, ix = _panel()
    f = price_factors(px, ix)
    g = px[px.symbol == "C"].reset_index(drop=True)
    fr = f[f.symbol == "C"].reset_index(drop=True)
    r = np.log(g.close).diff().to_numpy()
    m = np.log(ix.close).diff().to_numpy()
    t = 350
    w = slice(t - 249, t + 1)
    assert fr.vol_250[t] == pytest.approx(r[w].std(ddof=1))
    assert fr.vol_60[t] == pytest.approx(r[t - 59: t + 1].std(ddof=1))
    assert fr.beta_250[t] == pytest.approx(np.cov(r[w], m[w])[0, 1] / m[w].var(ddof=1))
    assert fr.amihud_250[t] == pytest.approx((np.abs(r) / g.traded_value.to_numpy())[w].mean())
    tl = t - 21
    w2 = slice(tl - 249, tl + 1)
    b = np.cov(r[w2], m[w2])[0, 1] / m[w2].var(ddof=1)
    e = r[w2] - b * m[w2]
    assert fr.resmom_12_1[t] == pytest.approx(e.mean() / e.std(ddof=1) * np.sqrt(len(e)))
    # too little history gives NaN, not a number from a short window
    assert np.isnan(fr.vol_250[100]) and np.isnan(fr.resmom_12_1[200])
    # beta of the more market-loaded stock is higher
    assert f[f.symbol == "C"].beta_250.iloc[-1] > f[f.symbol == "A"].beta_250.iloc[-1]


def test_no_look_ahead_future_prices_do_not_change_past_values():
    px, ix = _panel()
    f = price_factors(px, ix)
    cut = pd.bdate_range("2020-01-01", periods=400)[330]
    px2 = px.copy()
    later = px2.date > cut
    px2.loc[later, "close"] *= np.random.default_rng(9).uniform(0.5, 2.0, later.sum())
    ix2 = ix.copy()
    ix2.loc[ix2.date > cut, "close"] *= 1.7
    f2 = price_factors(px2, ix2)
    a, b = f[f.date <= cut], f2[f2.date <= cut]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_add_price_factors_joins_and_keeps_existing_columns():
    px, ix = _panel()
    rows = px[["date", "symbol"]].iloc[::7].assign(vol_60=-1.0)
    out = add_price_factors(rows, px, ix)
    assert (out["vol_60"] == -1.0).all()  # present already: left alone
    assert set(FACTOR_COLS) <= set(out.columns) and len(out) == len(rows)
    assert "vol_250" not in rows  # the caller's frame is not changed


def test_parse_blend():
    assert parse_blend("mom_12_1") == [("mom_12_1", 1, 1.0)]
    assert parse_blend(" mom_12_1, -vol_250*0.5 ,+x*0") == [("mom_12_1", 1, 1.0), ("vol_250", -1, 0.5)]
    assert parse_blend("") == []


def test_signed_blend_ranks_and_computes_missing_factors():
    px, ix = _panel(n_days=320)
    days = sorted(px.date.unique())[280:]
    oos = pd.DataFrame([{"date": d, "symbol": sy, "fwd_mid": 0.0} for d in days for sy in ("A", "B", "C")])
    s = replace(SETTINGS, rank_n=1, rank_every=20, rank_buffer=1.0, cost_round_trip=0.0)
    # all scores equal: the factor decides. "-vol_250" picks the calmest stock (A), "vol_250" the wildest (C)
    _, tr_lo, st_lo = simulate_ranked(oos, px, s, blend="-vol_250", index=ix)
    _, tr_hi, st_hi = simulate_ranked(oos, px, s, blend="vol_250", index=ix)
    assert st_lo["blend"] == "-vol_250" and st_hi["blend"] == "vol_250"
    assert tr_lo.loc[tr_lo.side == "buy", "symbol"].unique().tolist() == ["A"]
    assert tr_hi.loc[tr_hi.side == "buy", "symbol"].unique().tolist() == ["C"]
    # an unknown column is dropped and the blend turns off
    _, _, st = simulate_ranked(oos, px, s, blend="no_such_col", index=ix)
    assert st["blend"] == ""


def test_single_column_blend_equals_old_two_way_average():
    days = pd.bdate_range("2024-01-01", periods=60)
    px = pd.DataFrame([{"date": d, "symbol": sy, "open": 100.0 + i, "high": 100.0 + i, "low": 100.0 + i,
                        "close": 100.0 + i} for i, d in enumerate(days) for sy in "ABCD"])
    rng = np.random.default_rng(1)
    oos = pd.DataFrame([{"date": d, "symbol": sy, "fwd_mid": rng.normal(), "mom": rng.normal()}
                        for d in days for sy in "ABCD"])
    s = replace(SETTINGS, rank_n=2, rank_every=10, cost_round_trip=0.0)
    g = oos.groupby("date")
    manual = oos.assign(sc=((g["fwd_mid"].rank(pct=True) + g["mom"].rank(pct=True)) / 2))
    _, t1, _ = simulate_ranked(oos, px, s, blend="mom")
    _, t2, _ = simulate_ranked(manual, px, s, score="sc", blend="")
    pd.testing.assert_frame_equal(t1.reset_index(drop=True), t2.reset_index(drop=True))
