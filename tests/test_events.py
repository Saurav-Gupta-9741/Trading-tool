import numpy as np
import pandas as pd
import pytest

from ce.features.events import _last_argmax, add_event_features


def _frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    idx = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    vz = rng.normal(0, 1, n)
    f = pd.DataFrame({"symbol": "A", "date": d, "close": close, "volume_z": vz, "idx_close": idx,
                      "idx_ret_1": np.log(pd.Series(idx)).diff().to_numpy(), "atr_pct": 0.02})
    return f


def test_last_argmax_prefers_the_most_recent_tie_and_handles_gaps():
    z = np.array([np.nan, 1.0, 3.0, 3.0, 0.0, np.nan])
    assert list(_last_argmax(z, 3)) == [-1, 0, 0, 0, 1, 2]


def test_high_volume_day_is_found_and_described():
    f = _frame()
    f.loc[50, "volume_z"] = 9.0
    out = add_event_features(f, event_window=20)
    r = out.loc[55]
    assert r["hv_z"] == 9.0 and r["hv_age"] == pytest.approx(5 / 20)
    exp = np.log(f.close[50] / f.close[49]) - f.idx_ret_1[50]
    assert r["hv_ret"] == pytest.approx(exp)
    assert out.loc[70, "hv_z"] != 9.0            # out of the 20-day window


def test_no_feature_reads_the_future():
    f = _frame()
    cal = pd.DataFrame({"symbol": ["A", "A"], "date": pd.to_datetime(["2020-02-14", "2020-04-10"])})
    base = add_event_features(f, cal)
    g = f.copy()
    g.loc[80:, "close"] *= 1.5
    g.loc[80:, "volume_z"] = 20.0
    other = add_event_features(g, cal)
    cols = ["hv_z", "hv_ret", "hv_age", "res_react", "res_drift", "res_age"]
    pd.testing.assert_frame_equal(base.loc[:79, cols], other.loc[:79, cols])


def test_results_features_start_on_the_filing_day_and_expire():
    f = _frame()
    day = f["date"][30]
    out = add_event_features(f, pd.DataFrame({"symbol": ["A"], "date": [day]}), results_window=10)
    assert out.loc[:29, "res_age"].isna().all()
    assert out.loc[30, "res_age"] == 0 and out.loc[40, "res_age"] == 1 and np.isnan(out.loc[41, "res_age"])
    exp = (np.log(f.close[30] / f.close[28]) - np.log(f.idx_close[30] / f.idx_close[28])) / 0.02
    assert out.loc[30, "res_react"] == pytest.approx(exp)
    assert out.loc[35, "res_drift"] == pytest.approx(np.log(f.close[35] / f.close[30])
                                                     - np.log(f.idx_close[35] / f.idx_close[30]))


def test_filing_on_a_holiday_counts_from_the_next_session():
    f = _frame()
    sat = f["date"][30] + pd.Timedelta(days=(5 - f["date"][30].weekday()) % 7 or 7)
    out = add_event_features(f, pd.DataFrame({"symbol": ["A"], "date": [sat]}))
    first = out.index[out["res_age"].notna()][0]
    assert out.loc[first, "date"] > sat and out.loc[first - 1, "date"] < sat


def test_no_calendar_leaves_results_features_empty():
    out = add_event_features(_frame(), None)
    assert out[["res_react", "res_drift", "res_age"]].isna().all().all()
