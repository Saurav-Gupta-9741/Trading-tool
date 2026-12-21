"""Brazil loader (BovDB v1 tables) on a tiny hand-made fixture: no network, no real data."""
import numpy as np
import pandas as pd
import pytest

from ce.data import world, world_bovdb


def _price_rows(tid, days, px, factor, shares=1000):
    rows = []
    for i, d in enumerate(days):
        c = px[i]
        rows.append({"id_ticker": tid, "date": d.strftime("%Y-%m-%d"), "open": c, "high": c * 1.01, "low": c * 0.99,
                     "average": c, "close": c, "buy_offer": c, "business": 10, "sell_offer": c,
                     "amount_stock": shares, "volume": c * shares, "factor": factor[i]})
    return rows


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "DataBase_CSV"
    d.mkdir()
    days = pd.bdate_range("2010-01-04", periods=120)
    n = len(days)
    pd.DataFrame({"id_ticker": [1, 2, 3, 4, 5], "id_company": [1, 1, 2, 3, 4],
                  "ticker": ["PETR4", "PETR3", "OLDC3", "AAPL34", "SANB11"],
                  "codisi": ["BRPETRACNPR6", "BRPETRACNOR9", "BROLDCACNOR1", "BRAAPLBDR004", "BRSANBCDAM13"]}
                 ).to_csv(d / "ticker.csv", index=False)
    pd.DataFrame({"id_company": [1, 2, 3, 4], "company": ["PETROBRAS", "OLD CO", "APPLE", "SANTANDER"]}
                 ).to_csv(d / "company.csv", index=False)
    # PETR4: a 2-for-1 split on day 60 (nominal price halves, the factor halves with it: adjusted stays flat)
    px = np.r_[np.full(60, 80.0), np.full(n - 60, 40.0)]
    fac = np.r_[np.full(60, 2.0), np.full(n - 60, 1.0)]
    rows = _price_rows(1, days, px, fac, shares=5000)
    rows += _price_rows(2, days, np.full(n, 30.0), np.ones(n), shares=3000)
    rows += _price_rows(3, days[:90], np.linspace(10, 5, 90), np.ones(90), shares=4000)   # delisted after day 90
    rows += _price_rows(4, days, np.full(n, 50.0), np.ones(n), shares=9e6)                  # a BDR: left out
    rows += _price_rows(5, days, np.full(n, 20.0), np.ones(n), shares=2000)                 # a unit: kept
    bad = _price_rows(2, days[:1], [30.0], [0.0])                                          # zero factor: bad row
    bad[0]["date"] = "2009-12-31"
    pd.DataFrame(rows + bad).to_csv(d / "price.csv", index=False)
    pd.DataFrame({"symbol": ["PETR4.SA", "PETR3.SA", "SANB11.SA", "OLDC3.SA"],
                  "name": ["p", "p", "s", "o"], "sector": ["Energy", "Energy", "Financials", "Utilities"],
                  "isin": ["BRPETRACNPR6", "BRPETRACNOR9", "BRSANBCDAM13", "BRXXXXACNOR0"],   # OLDC3: other ISIN
                  "country": ["Brazil"] * 4}).to_csv(tmp_path / "SAO.csv", index=False)
    return tmp_path


def test_reads_only_shares_and_units(folder):
    t = world_bovdb.read_tickers(folder)
    assert set(t["symbol"]) == {"PETR4", "PETR3", "OLDC3", "SANB11"}


def test_prices_are_split_adjusted(folder):
    frames, dropped, _ = world_bovdb.read_frames(folder)
    f = {x["symbol"].iat[0]: x for x in frames}
    p = f["PETR4"]
    assert np.allclose(p["close"], 40.0)                         # 80 / 2 before the split, 40 / 1 after
    assert np.allclose(p["close"] * p["volume"], np.r_[np.full(60, 80.0), np.full(60, 40.0)] * 5000)  # BRL kept
    assert dropped == 1 and len(f["PETR3"]) == 120               # the zero-factor row is dropped, not unadjusted
    assert list(p.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]


def test_build_keeps_delisted_and_maps_sectors(folder):
    d = world_bovdb.build(folder, start="2010-01-01", top=4, min_days=60, sector_files=[folder / "SAO.csv"])
    p = d["prices"]
    assert set(p["symbol"]) == {"PETR4", "PETR3", "OLDC3", "SANB11"}
    assert p.groupby("symbol")["date"].max()["OLDC3"] < p["date"].max()     # delisted stock stays in
    assert d["_info"]["stocks_ending_before_last_date"] == 1
    m = d["meta"].set_index("symbol")["sector"].to_dict()
    assert m == {"PETR4": "ENERGY", "PETR3": "ENERGY", "SANB11": "FINANCIALS", "OLDC3": "UNKNOWN"}  # ISIN must match
    assert list(p.columns) == ["date", "symbol", "open", "high", "low", "close", "volume", "traded_value",
                               "delivery_pct"]
    assert d["_info"]["data_checks"]["unexplained_gaps"] == 0           # the split left no gap behind
    src = d["source"]["source"].iat[0]
    assert src.startswith("world_br:") and "CC BY-NC" in src and "delisted" in src
    assert len(d["index"]) == p["date"].nunique()


def test_cli_saves_under_source(folder, monkeypatch):
    saved = {}
    from ce.data import store

    monkeypatch.setattr(store, "save", lambda data, source: saved.update(data=data, source=source))
    world.main([str(folder), "--format", "bovdb", "--source", "world_br", "--start", "2010-01-01", "--top", "4",
                "--min-days", "60"])
    assert saved["source"] == "world_br" and len(saved["data"]["prices"])


def test_fix_level_shifts_back_adjusts_a_persistent_reverse_split_and_leaves_a_spike():
    import numpy as np
    import pandas as pd
    from ce.data.world_bovdb import fix_level_shifts
    d = pd.date_range("2010-01-01", periods=40, freq="B")
    close = np.r_[np.full(20, 0.06), np.full(20, 18.0)]             # x300 reverse split on day 20, factor missed
    df = pd.DataFrame({"date": d, "symbol": "X", "open": close, "high": close, "low": close, "close": close,
                       "volume": np.full(40, 1000.0)})
    out, n = fix_level_shifts(df)
    assert n == 1
    r = out["close"].pct_change().abs().max()
    assert r < 1e-9 and out["volume"].iloc[0] == 1000.0 / 300
    spike = np.full(40, 10.0); spike[20] = 100.0                   # one-day bad tick that reverts: not a level shift
    df2 = df.assign(open=spike, high=spike, low=spike, close=spike)
    out2, n2 = fix_level_shifts(df2)
    assert n2 == 0 and out2["close"].iloc[0] == 10.0
