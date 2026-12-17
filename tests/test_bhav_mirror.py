import numpy as np
import pandas as pd

from ce.data import bhav_mirror as bm


def _raw(days, syms, missing=()):
    rows = []
    for k, s in enumerate(syms):
        px = 100.0 + 10 * k
        for i, d in enumerate(days):
            if d in missing:
                continue
            prev = px
            if s == "SPLITCO" and i == 30:      # 2:1 split on day 30: NSE writes the adjusted previous close
                px = px / 2
                prev = px
            rows.append({"symbol": s, "date": d, "prev_close": prev, "open": px, "high": px * 1.01,
                         "low": px * 0.99, "close": px, "volume": 1000.0 + k, "delivery_pct": 50.0})
    return pd.DataFrame(rows)


def test_split_found_from_prev_close():
    days = pd.bdate_range("2024-01-01", periods=60)
    raw = _raw(days, ["SPLITCO"] + [f"S{i}" for i in range(60)])
    acts = bm.actions_from_prev_close(raw)
    assert list(acts["symbol"]) == ["SPLITCO"]
    assert acts["ex_date"].iloc[0] == days[30]
    assert abs(acts["ratio"].iloc[0] - 2.0) < 1e-9


def test_missing_mirror_day_is_not_an_action():
    days = pd.bdate_range("2024-01-01", periods=60)
    raw = _raw(days, [f"S{i}" for i in range(60)], missing={days[20]})
    # prices move a lot across the gap for every stock: looks like a mass "action" on one day
    raw.loc[raw["date"] == days[21], "prev_close"] = raw.loc[raw["date"] == days[21], "close"] / 1.5
    acts = bm.actions_from_prev_close(raw)
    assert acts.empty


def test_liquid_symbols_keeps_index_and_top_names():
    days = pd.bdate_range("2024-01-01", periods=10)
    raw = _raw(days, ["A", "B", "C"])
    keep = bm.liquid_symbols(raw, top=2, min_days=5)
    assert {"C", "B", bm.INDEX_SYMBOL} <= keep and "A" not in keep



def test_liquid_symbols_is_point_in_time():
    """Kept if top-N on any day it already had `min_days` rows; a brief liquid spell before a delisting still counts,
    a spike before the stock has enough history does not."""
    days = pd.bdate_range("2024-01-01", periods=30)
    raw = _raw(days, ["A", "B", "C"])
    late = raw[raw["symbol"] == "A"].copy()
    late["symbol"], late["volume"] = "SHORT", 1e6                   # very liquid only on its last 3 days
    late = late.iloc[:20]
    late.loc[late.index[:17], "volume"] = 1.0
    young = raw[raw["symbol"] == "A"].iloc[:4].copy()
    young["symbol"], young["volume"] = "YOUNG", 1e6                 # liquid only while it has < 5 rows
    keep = bm.liquid_symbols(pd.concat([raw, late, young], ignore_index=True), top=2, min_days=5)
    assert "SHORT" in keep and "YOUNG" not in keep

def test_sector_series_equal_weight_no_lookahead():
    days = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"date": np.repeat(days, 2), "symbol": ["X", "Y"] * 5,
                           "close": [100, 50, 110, 50, 110, 55, 121, 55, 121, 55]})
    meta = pd.DataFrame({"symbol": ["X", "Y"], "sector": ["IT", "IT"]})
    out = bm.sector_series(prices, meta).set_index("date")["IT"]
    assert out.iloc[0] == 1000
    # day 2: X +10%, Y 0% -> equal-weight log return
    assert abs(np.log(out.iloc[1] / out.iloc[0]) - np.log(1.1) / 2) < 1e-9
    # changing a later price does not move earlier values
    prices.loc[prices.index[-1], "close"] = 999
    out2 = bm.sector_series(prices, meta).set_index("date")["IT"]
    assert np.allclose(out.iloc[:4], out2.iloc[:4])


def test_bonus_after_missing_day_is_still_found():
    days = pd.bdate_range("2024-01-01", periods=60)
    syms = ["BONUSCO"] + [f"S{i}" for i in range(60)]
    raw = _raw(days, syms, missing={days[40]})
    # every stock moves +3% across the missing day; BONUSCO also has a 1:3 bonus (factor 4/3) on day 41
    m = raw["date"] == days[41]
    raw.loc[m, "prev_close"] = raw.loc[m, "close"] * 1.0  # PREV_CLOSE = missing day's close
    raw.loc[m, ["open", "high", "low", "close"]] *= 1.03
    raw.loc[m, "prev_close"] = raw.loc[m, "prev_close"] / 1.0
    # market move: our last close / PREV_CLOSE = 1/1.03 for all; for BONUSCO PREV_CLOSE is bonus-adjusted
    raw.loc[m, "prev_close"] = raw.loc[m, "prev_close"] * 1.03
    b = m & (raw["symbol"] == "BONUSCO")
    raw.loc[b, ["open", "high", "low", "close"]] /= 4 / 3
    raw.loc[b, "prev_close"] /= 4 / 3
    acts = bm.actions_from_prev_close(raw)
    assert list(acts["symbol"]) == ["BONUSCO"]
    assert abs(acts["ratio"].iloc[0] - 4 / 3) < 1e-9


def test_funds_are_not_stocks():
    assert bm.NOT_STOCKS.search("LIQUIDBEES") and bm.NOT_STOCKS.search("GOLDBEES") and bm.NOT_STOCKS.search("LIQUIDCASE")
    assert not bm.NOT_STOCKS.search("BHARATFORG") and not bm.NOT_STOCKS.search("RELIANCE")
