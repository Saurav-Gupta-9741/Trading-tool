"""Kit: messy raw input. Rows arrive shuffled, some twice (a bhavcopy file read twice, a re-sent day), and a freshly
downloaded CSV chunk (dates as text) is appended to stored data (dates as timestamps). Cleaning must de-duplicate and
sort, and nothing downstream may depend on the order the rows came in."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from ce.data.clean import clean_prices
from kits.scenarios import KIT_SETTINGS, clean, market_dates, raw_market, unadjusted_split

S = KIT_SETTINGS
SYM, EX_IDX = "STK005", 500


@pytest.fixture(scope="module")
def raw():
    m = raw_market()
    return m, market_dates(m)


def _messy(p, seed=0, dup_frac=0.05):
    rng = np.random.default_rng(seed)
    dups = p.sample(frac=dup_frac, random_state=seed)
    return pd.concat([p, dups], ignore_index=True).iloc[rng.permutation(len(p) + len(dups))].reset_index(drop=True)


def test_shuffled_and_duplicated_rows_clean_to_the_same_frame(raw):
    m, _ = raw
    want, acts_a, rep_a = clean_prices(m["prices"], m["corp_actions"])
    got, acts_b, rep_b = clean_prices(_messy(m["prices"]), m["corp_actions"])
    pd.testing.assert_frame_equal(got, want)
    assert rep_b.issues["duplicates"] == 0 and rep_b.ok == rep_a.ok
    assert len(acts_b) == len(acts_a)
    assert got.groupby("symbol")["date"].apply(lambda s: s.is_monotonic_increasing and s.is_unique).all()


def test_unrecorded_split_is_found_the_same_way_in_shuffled_input(raw):
    m, d = raw
    ms, _ = unadjusted_split(m, SYM, d[EX_IDX], 5.0)
    want, acts_a, _ = clean_prices(ms["prices"], m["corp_actions"])
    got, acts_b, _ = clean_prices(_messy(ms["prices"], seed=1), m["corp_actions"])
    assert ((acts_b["symbol"] == SYM) & (acts_b["ex_date"] == d[EX_IDX])).any()
    pd.testing.assert_frame_equal(got, want)


def test_conflicting_duplicate_keeps_one_row_per_day():
    m = raw_market(n_stocks=3)
    p = m["prices"]
    redo = p.sample(20, random_state=2).copy()
    redo["close"] *= 1.001                                   # a corrected re-send of the same day
    got, _, rep = clean_prices(pd.concat([p, redo], ignore_index=True))
    assert not got.duplicated(["date", "symbol"]).any() and rep.issues["duplicates"] == 0
    assert len(got) == len(p)


def test_panel_does_not_depend_on_input_row_order(raw):
    m, _ = raw
    c = clean(m)
    a = build_panel(c, S)
    rng = np.random.default_rng(5)
    shuffled = dict(c, prices=c["prices"].iloc[rng.permutation(len(c["prices"]))].reset_index(drop=True))
    b = build_panel(shuffled, S)
    key = ["symbol", "date"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b[a.columns])


def test_same_day_as_timestamp_and_as_text_is_one_row(raw):
    m, d = raw
    p = m["prices"]
    stored = p[p["date"] <= d[600]]
    fresh = p[p["date"] >= d[590]].copy()                    # overlaps the stored data by 11 days
    fresh["date"] = fresh["date"].dt.strftime("%Y-%m-%d")    # as read from a downloaded CSV
    got, _, rep = clean_prices(pd.concat([stored, fresh], ignore_index=True), m["corp_actions"])
    assert rep.issues["duplicates"] == 0
    assert len(got) == len(p)
