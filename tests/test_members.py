"""Point-in-time index membership: as-of lookup, ticker renames, and the universe restriction."""
import numpy as np
import pandas as pd

from ce.data.clean import point_in_time_universe
from ce.data.members import coverage, load_members, member_mask


def _files(tmp_path):
    snap = tmp_path / "members.csv"
    snap.write_text('date,count,tickers\n2020-01-01,2,"AAA,FB"\n2020-06-01,2,"AAA,BBB.B"\n2021-01-01,2,"BBB.B,FB"\n')
    ch = tmp_path / "changes.csv"
    ch.write_text("date,change,ticker,previous_ticker\n2020-06-01,added,BBB.B,\n2022-06-09,ticker_change,META,FB\n")
    return snap, ch


def test_as_of_and_renames(tmp_path):
    snap, ch = _files(tmp_path)
    m = load_members(snap, ch)
    assert set(m["symbol"]) == {"AAA", "META", "BBB-B"}  # FB is today's META; dots become dashes like price files
    rows = pd.DataFrame({"date": pd.to_datetime(["2019-12-31", "2020-01-01", "2020-05-29", "2020-06-01", "2020-12-31",
                                                 "2021-01-04", "2021-01-04"]),
                         "symbol": ["AAA", "AAA", "META", "META", "BBB-B", "AAA", "META"]})
    assert member_mask(rows, m).tolist() == [False, True, True, False, True, False, True]
    # without the changes file FB is not matched to META
    assert not member_mask(rows.iloc[[2]], load_members(snap)).any()


def test_long_format(tmp_path):
    p = tmp_path / "long.csv"
    p.write_text("date,symbol\n2020-01-01,AAA\n2020-01-01,BBB\n2020-03-01,BBB\n")
    m = load_members(p)
    rows = pd.DataFrame({"date": pd.to_datetime(["2020-02-01", "2020-03-02"]), "symbol": ["AAA", "AAA"]})
    assert member_mask(rows, m).tolist() == [True, False]


def test_mask_ignores_later_snapshots(tmp_path):
    """No look-ahead: the answer for a date is the same whether or not later snapshots exist."""
    snap, ch = _files(tmp_path)
    m = load_members(snap, ch)
    rows = pd.DataFrame({"date": pd.to_datetime(["2020-03-01"] * 3), "symbol": ["AAA", "META", "BBB-B"]})
    assert (member_mask(rows, m) == member_mask(rows, m[m["date"] <= "2020-03-01"])).all()


def test_universe_restricted_to_members(tmp_path):
    dates = pd.bdate_range("2019-01-01", periods=400)
    rows = []
    for k, sy in enumerate(["AAA", "BBB", "CCC"]):
        for d in dates:
            rows.append({"date": d, "symbol": sy, "traded_value": 1e6 * (3 - k)})
    prices = pd.DataFrame(rows)
    m = pd.DataFrame({"date": pd.to_datetime(["2019-01-01", "2020-01-01"]), "symbol": ["CCC", "BBB"]})
    full = point_in_time_universe(prices, 1, 20, 50)
    pit = point_in_time_universe(prices, 1, 20, 50, members=m)
    day = pd.Timestamp("2019-12-02")
    assert full[(full.date == day) & full.in_universe].symbol.tolist() == ["AAA"]
    assert pit[(pit.date == day) & pit.in_universe].symbol.tolist() == ["CCC"]
    late = pit[(pit.date >= "2020-01-01") & pit.in_universe]
    assert set(late.symbol) == {"BBB"}
    cov = coverage(m, ["BBB"], [day, pd.Timestamp("2020-02-03")])
    assert np.allclose(cov["share"], [0.0, 1.0])
