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
    # day 2: X +10%, Y 0% -> an equal-weight basket gains 5% (the average simple return)
    assert abs(out.iloc[1] / out.iloc[0] - 1.05) < 1e-9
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
    later = (raw["symbol"] == "BONUSCO") & (raw["date"] > days[41])     # a bonus is for good: the price stays down
    raw.loc[later, ["open", "high", "low", "close", "prev_close"]] /= 4 / 3
    acts = bm.actions_from_prev_close(raw)
    assert list(acts["symbol"]) == ["BONUSCO"]
    assert abs(acts["ratio"].iloc[0] - 4 / 3) < 1e-9


def test_funds_are_not_stocks():
    assert bm.NOT_STOCKS.search("LIQUIDBEES") and bm.NOT_STOCKS.search("GOLDBEES") and bm.NOT_STOCKS.search("LIQUIDCASE")
    assert not bm.NOT_STOCKS.search("BHARATFORG") and not bm.NOT_STOCKS.search("RELIANCE")


def test_fund_house_etfs_are_not_stocks():
    """Gold, silver and index ETFs that sat in the stock universe (HDFCSILVER, TATSILV, TATAGOLD were top-100 by
    traded value in the 2025-26 metals rally) or among the kept symbols."""
    etfs = ["HDFCSILVER", "TATSILV", "TATAGOLD", "HDFCGOLD", "AXISGOLD", "KOTAKGOLD", "ICICIGOLD", "SETFGOLD",
            "SBISILVER", "SILVER", "SILVER1", "GOLDSHARE", "GOLDADD", "KOTAKNIFTY", "ICICINIFTY", "NIFTYIWIN",
            "SETFNIF50", "SETFNIFBK", "SBINIFTY50", "SBIBANKNIF", "ICICIBANKN", "RELGOLD", "RETFMID150", "ICICILIQ",
            "KOTAKSILVE", "ALPHA", "PSUBANK", "HDFCMFGETF"]
    assert [e for e in etfs if not bm.NOT_STOCKS.search(e)] == []
    stocks = ["ICICIBANK", "KOTAKBANK", "AXISBANK", "HDFCBANK", "SBIN", "SBICARD", "SKYGOLD", "SHANTIGOLD", "GOLDIAM",
              "UTIAMC", "TATASTEEL", "TATACONSUM", "SILVERTUC", "ALPHAGEO", "RELINFRA", "HDFCLIFE", "LICI", "DSPL"]
    assert [x for x in stocks if bm.NOT_STOCKS.search(x)] == []


def _unadjusted(days, syms):
    """Raw bhavcopy rows the way the mirror writes them: PREV_CLOSE is simply the previous session's close."""
    raw = _raw(days, syms)
    raw = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
    return raw


def _set_path(raw, sym, start_idx, days, factor):
    """Divide `sym`'s prices from day `start_idx` on by `factor`, keeping PREV_CLOSE = previous close."""
    m = (raw["symbol"] == sym) & (raw["date"] >= days[start_idx])
    raw.loc[m, ["open", "high", "low", "close"]] /= factor
    s = raw["symbol"] == sym
    raw.loc[s, "prev_close"] = raw.loc[s, "close"].shift(1).fillna(raw.loc[s, "close"].iloc[0]).to_numpy()
    return raw


def test_split_with_unadjusted_prev_close_is_found_by_price_band():
    """Titan 2011, Tata Motors 2011, IRCTC 2021: the mirror's PREV_CLOSE is NOT adjusted on the ex-date, and the
    ex-day moves a few % too, so the old ratio tests missed them and history showed a fake -90% crash."""
    days = pd.bdate_range("2024-01-01", periods=60)
    syms = ["SPLIT10", "BONUS2", "DEMERGE"] + [f"S{i}" for i in range(60)]
    raw = _unadjusted(days, syms)
    raw = _set_path(raw, "SPLIT10", 30, days, 10 / 0.97)       # 10:1 split, stock also -3% on the ex-date
    raw = _set_path(raw, "BONUS2", 35, days, 2 * 1.04)         # 1:1 bonus, stock -4% too
    raw = _set_path(raw, "DEMERGE", 40, days, 1.42)            # demerger (NMDC 2022): an odd base-price reset
    acts = bm.actions_from_prev_close(raw).set_index("symbol")
    assert set(acts.index) == {"SPLIT10", "BONUS2", "DEMERGE"}
    assert acts.loc["SPLIT10", "ex_date"] == days[30] and abs(acts.loc["SPLIT10", "ratio"] - 10) < 1e-9
    assert acts.loc["BONUS2", "ex_date"] == days[35] and abs(acts.loc["BONUS2", "ratio"] - 2) < 1e-9
    assert acts.loc["DEMERGE", "ex_date"] == days[40] and abs(acts.loc["DEMERGE", "ratio"] - 1.42) < 1e-6


def test_one_day_misprint_is_not_an_action():
    days = pd.bdate_range("2024-01-01", periods=60)
    raw = _unadjusted(days, ["BADTICK"] + [f"S{i}" for i in range(60)])
    m = (raw["symbol"] == "BADTICK") & (raw["date"] == days[30])
    raw.loc[m, ["open", "high", "low", "close"]] /= 10                 # one bad row, then back to normal
    s = raw["symbol"] == "BADTICK"
    raw.loc[s, "prev_close"] = raw.loc[s, "close"].shift(1).fillna(100.0).to_numpy()
    assert bm.actions_from_prev_close(raw).empty


def test_moves_across_missing_days_are_not_actions():
    """A stock that fell ~17% on a day the mirror misses (ratio 1.2, a "simple fraction"), or 33% over the mirror's
    six-week hole of 2025, is a price move, not a bonus."""
    days = pd.bdate_range("2024-01-01", periods=120)
    syms = ["FELL", "FELL_LONG"] + [f"S{i}" for i in range(60)]
    missing = {days[40]} | set(days[70:100])
    raw = _raw(days, syms, missing=missing)
    raw = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
    for sym, i, f in (("FELL", 41, 1.2), ("FELL_LONG", 100, 1.5)):
        m = (raw["symbol"] == sym) & (raw["date"] >= days[i])
        raw.loc[m, ["open", "high", "low", "close", "prev_close"]] /= f   # PREV_CLOSE = missing day's close
    # every stock moves a little across each hole, so the mirror's gap days are recognisable
    for i in (41, 100):
        m = raw["date"] == days[i]
        raw.loc[m, "prev_close"] *= 1.01
    assert bm.actions_from_prev_close(raw).empty


def test_split_inside_long_mirror_hole_is_found():
    """Bajaj Finance's 1:2 split + 4:1 bonus (x10) fell inside the mirror's May-June 2025 hole: the price is a tenth
    and the share volume ten times what it was, so it is a split; the old fraction test kept it, keep it still."""
    days = pd.bdate_range("2024-01-01", periods=120)
    syms = ["SPLIT_LONG"] + [f"S{i}" for i in range(60)]
    missing = set(days[70:100])
    raw = _raw(days, syms, missing=missing).sort_values(["symbol", "date"]).reset_index(drop=True)
    m = (raw["symbol"] == "SPLIT_LONG") & (raw["date"] >= days[100])
    raw.loc[m, ["open", "high", "low", "close", "prev_close"]] /= 10 * 0.98
    raw.loc[m, "volume"] *= 10
    raw.loc[raw["date"] == days[100], "prev_close"] *= 1.01
    acts = bm.actions_from_prev_close(raw)
    assert list(acts["symbol"]) == ["SPLIT_LONG"] and acts["ex_date"].iloc[0] == days[100]
    assert abs(acts["ratio"].iloc[0] - 10) < 1e-9


def test_renamed_symbol_keeps_its_history():
    """INFOSYSTCH -> INFY (2011), LTI -> LTIM -> LTM: the new symbol's first PREV_CLOSE is the old symbol's last close.
    A new listing the same day (PREV_CLOSE = its issue price) is not a rename."""
    days = pd.bdate_range("2024-01-01", periods=60)
    raw = _raw(days, ["CO"] + [f"S{i}" for i in range(5)])
    co = raw["symbol"] == "CO"
    for c in ("open", "high", "low", "close"):
        raw.loc[co, c] *= np.linspace(1, 1.3, 60)
    raw.loc[co, "prev_close"] = raw.loc[co, "close"].shift(1).fillna(100.0).to_numpy()
    raw.loc[co & (raw["date"] <= days[20]), "symbol"] = "OLD"
    raw.loc[co & (raw["date"] > days[20]) & (raw["date"] <= days[40]), "symbol"] = "MID"
    raw.loc[co & (raw["date"] > days[40]), "symbol"] = "NEW"
    ipo = raw[(raw["symbol"] == "S0") & (raw["date"] > days[40])].copy()
    ipo["symbol"], ipo["prev_close"] = "IPO", 55.0    # listed on day 41, issue price 55
    raw = pd.concat([raw, ipo], ignore_index=True)
    ch = bm.symbol_changes(raw)
    assert ch == {"OLD": "NEW", "MID": "NEW"}
    out = bm.apply_symbol_changes(raw, ch)
    assert out.loc[out["symbol"] == "NEW", "date"].nunique() == 60      # one unbroken history under today's name
    assert "IPO" in set(out["symbol"])


def test_trade_for_trade_series_fills_the_hole():
    """A stock moved from EQ to BE (trade-for-trade) for a while is still trading: its BE rows fill the hole, and on
    a day with both an EQ and a BE row the EQ row wins."""
    days = pd.bdate_range("2024-01-01", periods=10)
    eq = pd.DataFrame({"symbol": "X", "date": days, "series_rank": 0, "close": np.arange(10.0)})
    be = eq.iloc[3:7].assign(series_rank=1, close=-1.0)
    eq = eq.drop(index=[3, 4, 5])                      # EQ missing on days 3-5, BE present on days 3-6
    out = bm.merge_series(pd.concat([be, eq], ignore_index=True))
    assert list(out["date"]) == list(days)
    assert list(out["close"]) == [0, 1, 2, -1, -1, -1, 6, 7, 8, 9]
    assert "series_rank" not in out


def test_partial_file_is_a_missing_day():
    """The mirror's file for 2022-05-04 holds 10 stocks: it is dropped, not read as a day most stocks skipped."""
    days = pd.bdate_range("2024-01-01", periods=40)
    raw = _raw(days, [f"S{i}" for i in range(50)])
    raw = raw[(raw["date"] != days[30]) | raw["symbol"].isin(["S0", "S1"])]
    out, dropped = bm.drop_partial_days(raw)
    assert dropped == [str(days[30].date())]
    assert days[30] not in set(out["date"]) and out["date"].nunique() == 39


def test_split_after_a_short_suspension_is_found_but_a_relisting_is_not():
    """Dolphin 2024 (10:1 split after one session off) and a 1:10 consolidation whose PREV_CLOSE NSE adjusted
    (CCAvenue 2026) are share-count changes; a stock relisted after two years with a discovered price is not."""
    days = pd.bdate_range("2023-01-01", periods=300)
    syms = ["SPLITHOLE", "CONSOL", "RELIST"] + [f"S{i}" for i in range(40)]
    raw = _unadjusted(days, syms)
    raw = raw[~((raw["symbol"] == "SPLITHOLE") & (raw["date"] == days[100]))]
    raw = raw[~((raw["symbol"] == "CONSOL") & raw["date"].isin(days[150:154]))]
    raw = raw[~((raw["symbol"] == "RELIST") & raw["date"].isin(days[20:280]))].reset_index(drop=True)
    for sym, i, f in (("SPLITHOLE", 101, 10 * 0.98), ("CONSOL", 154, 0.1), ("RELIST", 280, 2.0)):
        m = (raw["symbol"] == sym) & (raw["date"] >= days[i])
        raw.loc[m, ["open", "high", "low", "close"]] /= f
        s = raw["symbol"] == sym
        raw.loc[s, "prev_close"] = raw.loc[s, "close"].shift(1).fillna(100.0).to_numpy()
    first = (raw["symbol"] == "CONSOL") & (raw["date"] == days[154])
    raw.loc[first, "prev_close"] /= 0.1                          # NSE wrote the consolidated previous close
    acts = bm.actions_from_prev_close(raw).set_index("symbol")
    assert set(acts.index) == {"SPLITHOLE", "CONSOL"}
    assert abs(acts.loc["SPLITHOLE", "ratio"] - 10) < 1e-9 and abs(acts.loc["CONSOL", "ratio"] - 0.1) < 1e-9


def test_stale_prev_close_on_a_series_switch_is_not_an_action():
    """SFCL, 23 Apr 2015: moved from EQ to BE; the BE row's PREV_CLOSE (58.15) is that series' own old close, not the
    EQ close of the day before (167.70), while the stock opened at 163. Read as an adjusted previous close it was a
    2.9:1 "split" that tripled all earlier prices. A real split on the day of a switch is still found by the band."""
    days = pd.bdate_range("2024-01-01", periods=80)
    syms = ["SWITCH", "SWSPLIT"] + [f"S{i}" for i in range(60)]
    raw = _set_path(_unadjusted(days, syms), "SWSPLIT", 40, days, 2.0)
    raw["series_rank"] = 0
    later = raw["symbol"].isin(["SWITCH", "SWSPLIT"]) & (raw["date"] >= days[40])
    raw.loc[later, "series_rank"] = 1                                   # EQ -> BE from day 40
    first = raw["symbol"].isin(["SWITCH", "SWSPLIT"]) & (raw["date"] == days[40])
    raw.loc[first, "prev_close"] = raw.loc[first, "close"] / 2.9         # the BE series' own stale close
    merged = bm.merge_series(raw)
    acts = bm.actions_from_prev_close(merged).set_index("symbol")
    assert set(acts.index) == {"SWSPLIT"}
    assert abs(acts.loc["SWSPLIT", "ratio"] - 2.0) < 1e-9 and acts.loc["SWSPLIT", "ex_date"] == days[40]
    sw = merged[merged["symbol"] == "SWITCH"].set_index("date")
    assert sw.loc[days[40], "prev_close"] == sw.loc[days[39], "close"]   # replaced by the close we have


def test_rename_across_a_missing_mirror_day_keeps_its_history():
    """RUCHI -> PATANJALI: last RUCHI row 11 Jul 2022, the mirror has no file for the 12th, first PATANJALI row the
    13th with PREV_CLOSE = the 12th's close (1054.70 against RUCHI's 1046.25). Not an exact match, but on a day the
    mirror is known to miss it is the same stock. An IPO that day (PREV_CLOSE = issue price) is still not a rename."""
    days = pd.bdate_range("2024-01-01", periods=60)
    raw = _raw(days, ["CO"] + [f"S{i}" for i in range(20)], missing={days[21]})
    nxt = raw["date"] == days[22]
    raw.loc[nxt, "prev_close"] *= 1.01                  # every stock moved on the missing day
    co = raw["symbol"] == "CO"
    raw.loc[co & (raw["date"] <= days[20]), "symbol"] = "OLDCO"
    raw.loc[co & (raw["date"] > days[20]), "symbol"] = "NEWCO"
    raw.loc[co & nxt, "prev_close"] = raw.loc[co & nxt, "close"] * 1.008
    ipo = raw[(raw["symbol"] == "S3") & (raw["date"] >= days[22])].copy()
    ipo["symbol"] = "IPO"
    ipo.loc[ipo["date"] == days[22], "prev_close"] = 60.0
    gone = raw[(raw["symbol"] == "S4") & (raw["date"] <= days[20])].copy()
    gone["symbol"] = "GONE"                             # stops trading the same day, nothing like the IPO's price
    raw = pd.concat([raw, ipo, gone], ignore_index=True)
    ch = bm.symbol_changes(raw)
    assert ch == {"OLDCO": "NEWCO"}
    out = bm.apply_symbol_changes(raw, ch)
    assert out.loc[out["symbol"] == "NEWCO", "date"].nunique() == 59


def test_series_switch_after_a_missing_mirror_day_keeps_nse_prev_close():
    """KESORAMIND, 11 Mar 2025: EQ -> BE the day after a file the mirror misses, PREV_CLOSE 9.71 (NSE's adjusted
    close after the cement demerger) against our 204.72 from two files back. On such a day every PREV_CLOSE differs
    from the close we have, so it is left as NSE wrote it."""
    days = pd.bdate_range("2024-01-01", periods=60)
    raw = _raw(days, ["SW"] + [f"S{i}" for i in range(20)], missing={days[30]})
    raw.loc[raw["date"] == days[31], "prev_close"] *= 1.01
    raw["series_rank"] = np.where((raw["symbol"] == "SW") & (raw["date"] >= days[31]), 1, 0)
    sw = (raw["symbol"] == "SW") & (raw["date"] == days[31])
    raw.loc[sw, "prev_close"] = 5.0
    out = bm.merge_series(raw)
    assert out.loc[(out["symbol"] == "SW") & (out["date"] == days[31]), "prev_close"].iloc[0] == 5.0


def test_no_rename_across_a_long_mirror_hole_or_from_a_rights_entitlement():
    """Over the mirror's 4-16 Dec 2026 hole HINDWAREAP stopped and a fund (IVZBSEBK10) started near its old price;
    VALIANT-RE (a rights entitlement, 7 rows) stopped the day before a new fund listed at 10. Neither is a rename."""
    days = pd.bdate_range("2024-01-01", periods=60)
    hole = set(days[30:36])
    raw = _raw(days, ["CO", "RT"] + [f"S{i}" for i in range(20)], missing=hole | {days[10]})
    raw.loc[raw["date"].isin([days[36], days[11]]), "prev_close"] *= 1.01
    co, rt = raw["symbol"] == "CO", raw["symbol"] == "RT"
    raw.loc[co & (raw["date"] < days[30]), "symbol"] = "OLDCO"
    raw.loc[co & (raw["date"] > days[30]), "symbol"] = "LATER"
    raw.loc[co & (raw["date"] == days[36]), "prev_close"] = raw.loc[co & (raw["date"] == days[36]), "close"] * 1.06
    raw = raw[~(rt & ((raw["date"] < days[3]) | ((raw["date"] > days[9]) & (raw["date"] < days[11]))))].copy()
    raw.loc[rt & (raw["date"] <= days[9]), "symbol"] = "VALIANT-RE"
    raw.loc[rt & (raw["date"] >= days[11]), "symbol"] = "NEWFUND"
    assert bm.symbol_changes(raw) == {}
