"""Results-date features: they never read a price or a filing after the row's own date."""
import numpy as np
import pandas as pd

from ce.features.earnings_events import blend, ear_panel, eap_flag


def _market(n=300, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for s in ("AAA", "BBB"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        rows.append(pd.DataFrame({"date": dates, "symbol": s, "close": c}))
    idx = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=dates)
    cal = pd.DataFrame({"symbol": ["AAA", "AAA", "BBB"], "date": [dates[50], dates[120], dates[200]]})
    return pd.concat(rows, ignore_index=True), idx, cal, dates


def test_ear_known_only_from_the_day_after_and_uses_d_minus_2_to_d_plus_1():
    prices, idx, cal, dates = _market()
    e = ear_panel(prices, idx, cal, hold=63)
    a = e[e["symbol"] == "AAA"].set_index("date")["ear"]
    assert dates[50] not in a.index and dates[51] in a.index        # not on the filing day, yes the day after
    c = prices[prices["symbol"] == "AAA"].set_index("date")["close"]
    want = np.log(c[dates[51]] / c[dates[48]]) - np.log(idx[dates[51]] / idx[dates[48]])
    assert np.isclose(a[dates[51]], want)
    assert dates[51 + 63] in a.index and dates[51 + 64] not in a.index  # held 63 trading days, then missing
    assert dates[120] not in a.index                                    # next filing (day 120) not yet usable
    want2 = np.log(c[dates[121]] / c[dates[118]]) - np.log(idx[dates[121]] / idx[dates[118]])
    assert np.isclose(a[dates[121]], want2)


def test_ear_ignores_the_future():
    prices, idx, cal, dates = _market()
    full = ear_panel(prices, idx, cal)
    for cut in (51, 52, 121, 201, 250):
        t = dates[cut]
        part = ear_panel(prices[prices["date"] <= t], idx[idx.index <= t], cal)
        f = full[full["date"] <= t].reset_index(drop=True)
        pd.testing.assert_frame_equal(f, part.reset_index(drop=True))
    # scrambling every price after t leaves values at t unchanged
    t = dates[130]
    p2 = prices.copy()
    p2.loc[p2["date"] > t, "close"] *= 3.0
    f2 = ear_panel(p2, idx, cal)
    pd.testing.assert_frame_equal(full[full["date"] <= t].reset_index(drop=True),
                                  f2[f2["date"] <= t].reset_index(drop=True))


def test_eap_reads_only_old_filings():
    cal = pd.DataFrame({"symbol": ["AAA", "AAA"], "date": pd.to_datetime(["2020-03-02", "2021-03-01"])})
    rows = pd.DataFrame({"symbol": "AAA", "date": pd.to_datetime(["2020-12-01", "2021-02-10", "2021-04-01",
                                                                   "2020-02-01"])})
    v = eap_flag(rows, cal, ahead=30, min_age=300)
    assert np.isnan(v.iloc[0]) and v.tolist()[1:3] == [1.0, 0.0] and np.isnan(v.iloc[3])
    # adding a filing that lies after every row date changes nothing
    cal2 = pd.concat([cal, pd.DataFrame({"symbol": ["AAA"], "date": pd.to_datetime(["2021-02-20"])})])
    pd.testing.assert_series_equal(v, eap_flag(rows, cal2, ahead=30, min_age=300))


def test_blend_missing_feature_is_middle_rank():
    r = pd.DataFrame({"date": pd.Timestamp("2021-01-04"), "symbol": list("abcd"), "s": [1.0, 2, 3, 4],
                      "f": [np.nan, 1.0, 0.0, np.nan]})
    b = blend(r, "s", "f")
    assert np.allclose(b["score_blend"], [(0.25 + 0.5) / 2, (0.5 + 1.0) / 2, (0.75 + 0.5) / 2, (1.0 + 0.5) / 2])
