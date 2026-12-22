import numpy as np
import pandas as pd
import pytest

from ce.data import world


def _write(folder, sym, df, sub="nyse"):
    d = folder / sub / sym
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{sym}.csv", index=False)


def _stock(days, start_px, seed, vol=1000.0):
    rng = np.random.default_rng(seed)
    close = start_px * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    open_ = close * np.exp(rng.normal(0, 0.003, len(days)))
    return pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Open": open_, "High": np.maximum(open_, close) * 1.01,
                         "Low": np.minimum(open_, close) * 0.99, "Close": close, "Volume": vol,
                         "Daily_Return": 0.0})


@pytest.fixture
def folder(tmp_path):
    days = pd.bdate_range("2020-01-01", periods=80)
    _write(tmp_path, "AAA", _stock(days, 100, 1, vol=5000), "nasdaq")
    _write(tmp_path, "BBB", _stock(days, 50, 2, vol=3000))
    _write(tmp_path, "CCC", _stock(days, 20, 3, vol=10))           # least liquid: cut by top=3? no, DDD is shorter
    _write(tmp_path, "DDD", _stock(days[:30], 10, 4, vol=9e9))     # too short: dropped by min_days
    bad = _stock(days, 30, 5, vol=2000)
    bad.loc[5, "Close"] = -1.0                                      # non-positive price
    bad.loc[6, "Open"] = np.nan                                     # missing price
    bad.loc[7, "Date"] = "not a date"                               # bad date
    bad.loc[8, "High"] = bad.loc[8, "Low"] * 0.5                    # high below low
    bad.loc[9, "Volume"] = -5                                       # negative volume
    bad.loc[10, "High"] = max(bad.loc[10, "Open"], bad.loc[10, "Close"]) * 0.9999  # float rounding: repaired
    bad = pd.concat([bad, bad.iloc[[20]]])                          # duplicate date
    _write(tmp_path, "BRK.B", bad)
    lst = tmp_path / "ticker_list"
    lst.mkdir()
    pd.DataFrame({"Symbol": ["AAA", "BBB", "BRK/B", "CCC"], "Name": list("abcd"), "Market Cap": [1, 2, 3, 4],
                  "Country": ["United States"] * 4, "Sector": ["Technology", "Finance", "Finance", ""]}
                 ).to_csv(lst / "nyse_USA.csv", index=False)
    return tmp_path


def test_parse_and_drop_bad_rows(folder):
    df, dropped = world.read_price_file(folder / "nyse" / "BRK.B" / "BRK.B.csv")
    assert dropped == 6
    assert len(df) == 75
    assert df["symbol"].iat[0] == "BRK-B"
    assert list(df.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert not df["date"].duplicated().any() and df["date"].is_monotonic_increasing
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()


def test_build_shapes(folder):
    d = world.build(folder, start="2019-01-01", top=3, min_days=60, workers=1)
    p = d["prices"]
    assert list(p.columns) == ["date", "symbol", "open", "high", "low", "close", "volume", "traded_value",
                               "delivery_pct"]
    assert set(p["symbol"]) == {"AAA", "BBB", "BRK-B"}       # DDD too short, CCC least liquid of the rest
    assert np.allclose(p["traded_value"], p["close"] * p["volume"])
    assert p["delivery_pct"].isna().all()
    assert d["corp_actions"].empty and list(d["corp_actions"].columns) == ["symbol", "ex_date", "ratio", "kind"]
    assert list(d["index"].columns) == ["date", "open", "close"]
    assert {"date", "vix"} <= set(d["macro"].columns)
    assert d["macro"]["vix"].iloc[25:].notna().all()
    m = d["meta"].set_index("symbol")["sector"]
    assert m.to_dict() == {"AAA": "TECHNOLOGY", "BBB": "FINANCE", "BRK-B": "FINANCE"}
    assert set(d["sectors"].columns) == {"date", "TECHNOLOGY", "FINANCE"}
    assert len(d["sectors"]) == len(d["index"]) == p["date"].nunique()
    assert d["_info"]["bad_rows_dropped"] >= 6
    assert "SURVIVORSHIP" in d["source"]["source"].iat[0]


def test_no_sector_list_gives_all(tmp_path):
    days = pd.bdate_range("2020-01-01", periods=40)
    for i, s in enumerate(["X", "Y"]):
        _write(tmp_path, s, _stock(days, 10 + i, i))
    d = world.build(tmp_path, start="2019-01-01", min_days=30, workers=1)
    assert set(d["meta"]["sector"]) == {"ALL"}
    assert list(d["sectors"].columns) == ["date", "ALL"]


def test_index_and_sectors_have_no_lookahead(folder):
    d = world.build(folder, start="2019-01-01", top=3, min_days=60, workers=1)
    p = d["prices"]
    cut = p["date"].sort_values().unique()[50]
    p2 = p.copy()
    late = p2["date"] > cut
    p2.loc[late, ["open", "high", "low", "close"]] *= 3.0     # rewrite the future
    i1, i2 = world.ew_index(p), world.ew_index(p2)
    early = i1["date"] <= cut
    assert np.allclose(i1.loc[early, ["open", "close"]], i2.loc[early, ["open", "close"]])
    assert not np.allclose(i1.loc[~early, "close"], i2.loc[~early, "close"])
    s1, s2 = world.sector_series(p, d["meta"]), world.sector_series(p2, d["meta"])
    e = s1["date"] <= cut
    assert np.allclose(s1.loc[e, ["FINANCE", "TECHNOLOGY"]], s2.loc[e, ["FINANCE", "TECHNOLOGY"]])


def test_index_is_equal_weight_of_same_day_returns():
    days = pd.bdate_range("2021-01-04", periods=3)
    p = pd.DataFrame({"date": list(days) * 2, "symbol": ["A"] * 3 + ["B"] * 3,
                      "open": [10, 11, 12, 20, 20, 20], "close": [10, 11, 12, 20, 20, 40.0]})
    # B is missing on day 2: its day-3 return (day 2 -> day 3) has no day-2 close, so it is left out
    p = p.drop(index=4)
    idx = world.ew_index(p, base=100.0)
    r = np.log(idx["close"]).diff()
    assert np.isclose(r.iloc[1], np.log(11 / 10) / 1)        # only A traded on both day 1 and day 2
    assert np.isclose(r.iloc[2], np.log(12 / 11))            # B skipped: no day-2 close
    assert np.isclose(idx["open"].iloc[1], idx["close"].iloc[0] * np.exp(np.log(11 / 10)))


def test_pool_is_chosen_point_in_time(tmp_path):
    """The pool must not be picked by traded value in the file's last year: a stock that was big early and then
    faded belongs in it, as it was tradeable then; a stock that only became big later must not push it out."""
    days = pd.bdate_range("2020-01-01", periods=300)
    early = _stock(days, 100, 1, vol=1.0)
    early.loc[:149, "Volume"] = 1e6                     # very liquid in the first half, then nearly dead
    late = _stock(days, 100, 2, vol=1.0)
    late.loc[150:, "Volume"] = 1e6                      # a future winner: liquid only in the second half
    _write(tmp_path, "EARLY", early)
    _write(tmp_path, "LATE", late)
    _write(tmp_path, "MID", _stock(days, 100, 3, vol=1000.0))
    d = world.build(tmp_path, start="2019-01-01", top=1, min_days=200, rank_days=60, workers=1)
    assert set(d["prices"]["symbol"]) == {"EARLY", "LATE"}


def test_index_holds_only_stocks_in_the_top_that_day(tmp_path):
    """The pool keeps every stock that was ever in the top, so the index must not average a stock on days it was far
    outside it: SMALL is illiquid (and runs up 40%) in the first half and only joins the top later."""
    days = pd.bdate_range("2020-01-01", periods=300)
    a, b = _stock(days, 100, 1, vol=2000.0), _stock(days, 100, 2, vol=1000.0)
    small = _stock(days, 10, 3, vol=1.0)
    small.loc[:149, "Close"] = 10 * np.exp(np.linspace(0, np.log(1.4), 150))
    small.loc[:149, "Open"] = small.loc[:149, "Close"]
    small["High"], small["Low"] = small[["Open", "Close"]].max(axis=1) * 1.01, small[["Open", "Close"]].min(axis=1) * 0.99
    small.loc[150:, "Volume"] = 1e7
    for s, df in (("AAA", a), ("BBB", b), ("SMALL", small)):
        _write(tmp_path, s, df)
    d = world.build(tmp_path, start="2019-01-01", top=2, min_days=200, rank_days=60, workers=1)
    assert set(d["prices"]["symbol"]) == {"AAA", "BBB", "SMALL"}
    r = np.log(d["index"].set_index("date")["close"]).diff()
    c = d["prices"].pivot(index="date", columns="symbol", values="close")
    ab = np.log1p(c[["AAA", "BBB"]].pct_change().mean(axis=1))
    sl = slice(days[70], days[140])
    assert np.allclose(r[sl], ab[sl])


def test_index_return_is_mean_of_simple_returns():
    """An equal-weight index rebalanced daily earns the average of the stocks' simple returns. The average of log
    returns is lower by about half the cross-sectional variance (several points a year), which flattered every
    "vs index" figure for markets whose index the engine builds itself (US, Brazil)."""
    days = pd.bdate_range("2021-01-04", periods=2)
    p = pd.DataFrame({"date": list(days) * 2, "symbol": ["A", "A", "B", "B"],
                      "open": [10, 11.0, 10, 9.0], "close": [10, 11.0, 10, 9.0]})   # +10% and -10%: average 0
    idx = world.ew_index(p, base=100.0)
    assert np.isclose(idx["close"].iloc[1], 100.0)
    assert np.isclose(idx["open"].iloc[1], 100.0)
    meta = pd.DataFrame({"symbol": ["A", "B"], "sector": ["S", "S"]})
    assert np.isclose(world.sector_series(p, meta)["S"].iloc[1], 1000.0)
