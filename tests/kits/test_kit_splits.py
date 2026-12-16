"""Kit 5: splits and bonuses in raw (unadjusted) prices, and a real crash that looks like one."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import drop_bad_windows
from ce.data.clean import clean_prices
from ce.features.technical import build_features
from ce.labels.triple_barrier import label_panel
from kits.scenarios import KIT_SETTINGS, OHLC, clean, market_dates, overnight_gaps, raw_market, unadjusted_split

S = KIT_SETTINGS
SYM = "STK005"      # a name the synthetic market never splits on its own
EX_IDX = 500


@pytest.fixture(scope="module")
def raw():
    m = raw_market()
    return m, market_dates(m)


def _labels(m, sym):
    p = m["prices"][m["prices"]["symbol"] == sym].sort_values("date").reset_index(drop=True)
    f = build_features(p, m["index"], atr_window=S.atr_window)
    lab = label_panel(p, f, S.horizon, S.target_atr, S.stop_atr, S.cost_round_trip)
    lab = drop_bad_windows(p, lab, S.horizon, S.max_overnight_gap)
    return lab.merge(f[["symbol", "date", "atr_pct", "volume_z"]], on=["symbol", "date"]).set_index("date")


def test_split_with_record_is_back_adjusted(raw):
    m, d = raw
    ms, rec = unadjusted_split(m, SYM, d[EX_IDX], 5.0)
    assert overnight_gaps(ms["prices"], SYM).abs().max() > 1.5        # the raw data really has the jump
    acts = pd.concat([m["corp_actions"], rec], ignore_index=True)
    c = clean(ms, acts)
    assert overnight_gaps(c["prices"], SYM).abs().max() < S.max_overnight_gap
    # adjusted history before the ex-date is the raw history divided by 5
    before = c["prices"][(c["prices"]["symbol"] == SYM) & (c["prices"]["date"] < d[EX_IDX])]
    orig = m["prices"][(m["prices"]["symbol"] == SYM) & (m["prices"]["date"] < d[EX_IDX])]
    assert np.allclose(before["close"].to_numpy() * 5, orig.sort_values("date")["close"].to_numpy())


def test_labels_around_split_match_a_stock_that_never_split(raw):
    m, d = raw
    ms, rec = unadjusted_split(m, SYM, d[EX_IDX], 5.0)
    split = _labels(clean(ms, pd.concat([m["corp_actions"], rec], ignore_index=True)), SYM)
    never = _labels(clean(m), SYM)
    near = (split.index >= d[EX_IDX - 30]) & (split.index <= d[EX_IDX + 30])
    assert split.loc[near, "label"].notna().all(), "a recorded split must not blank trades across it"
    for c in ("label", "r_mult", "ret_net", "fwd_ret", "atr_pct", "volume_z"):
        a, b = split[c].to_numpy(float), never[c].to_numpy(float)
        assert (np.isnan(a) == np.isnan(b)).all(), c
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), rtol=1e-9, atol=1e-12), c


EX_GRID = range(150, 751, 40)   # 16 evenly spaced ex-dates across the series


def _one_symbol(m, sym):
    return dict(m, prices=m["prices"][m["prices"]["symbol"] == sym].reset_index(drop=True))


def _detected(c, sym, ex):
    a = c["corp_actions"]
    return bool(((a["symbol"] == sym) & (a["ex_date"] == ex)).any())


@pytest.mark.parametrize("ratio", [2.0, 5.0, 10.0])
def test_unrecorded_split_is_either_adjusted_or_left_unscored(raw, ratio):
    """No record in the official file, volume scales with the split as it does in reality. Most such splits are
    detected from price + volume; any that are not must at least never be scored as a -50%..-90% trade."""
    m, d = raw
    hits = 0
    for ix in EX_GRID:
        ms, _ = unadjusted_split(_one_symbol(m, SYM), SYM, d[ix], ratio)
        c = clean(ms, m["corp_actions"])
        if _detected(c, SYM, d[ix]):
            hits += 1
            assert overnight_gaps(c["prices"], SYM).abs().max() < S.max_overnight_gap
        else:
            lab = _labels(c, SYM)
            crossing = (lab.index >= d[ix - S.horizon]) & (lab.index < d[ix])
            assert lab.loc[crossing, "label"].isna().all() and lab.loc[crossing, "r_mult"].isna().all()
    assert hits / len(EX_GRID) >= 0.75


@pytest.mark.xfail(strict=True, reason=(
    "WEAKNESS ce.data.clean.detect_corporate_actions: the volume test uses the ex-date's volume alone against the "
    "prior 20-day median (needs > 0.6 x ratio). On a quiet ex-date (raw volume < ~0.6x its median, about 1 day in 10 "
    "for this market) a real split whose volume scales by exactly the split ratio is missed, so without an official "
    "record it is not adjusted and every trade across it is thrown away by drop_bad_windows. Comparing median volume "
    "for a few days after vs before the ex-date would catch these."))
def test_every_unrecorded_split_with_matching_volume_is_detected(raw):
    m, d = raw
    missed = []
    for ix in EX_GRID:
        ms, _ = unadjusted_split(_one_symbol(m, SYM), SYM, d[ix], 5.0)
        if not _detected(clean(ms, m["corp_actions"]), SYM, d[ix]):
            missed.append(str(d[ix].date()))
    assert not missed, missed


def test_split_with_no_volume_evidence_and_no_record_is_blanked_not_scored(raw):
    """Bad data: the price drops 5x but volume does not move and no record exists. It is not adjusted (could be a
    crash), so trades across it must be left unscored rather than booked as a -80% loss."""
    m, d = raw
    ms, _ = unadjusted_split(m, SYM, d[EX_IDX], 5.0)
    p = ms["prices"]
    r = (p["symbol"] == SYM) & (p["date"] >= d[EX_IDX])
    p.loc[r, "volume"] /= 5.0
    lab = _labels(clean(ms, m["corp_actions"]), SYM)
    crossing = (lab.index >= d[EX_IDX - S.horizon]) & (lab.index < d[EX_IDX])
    assert lab.loc[crossing, "label"].isna().all()
    assert lab.loc[crossing, "r_mult"].isna().all()
    assert lab.loc[lab.index < d[EX_IDX - S.horizon - 1], "label"].notna().sum() > 300


@pytest.mark.xfail(strict=True, reason=(
    "BUG ce.data.clean.clean_prices/detect_corporate_actions: a genuine ~33% overnight crash on heavy volume is "
    "matched to the 1.5 (2:3 bonus) ratio (price within 4%, volume > 0.6*1.5 = 0.9x its median, which any crash day "
    "meets), and clean_prices adds this detection even when an official corporate-action file is supplied that "
    "lists no action for the stock. The crash is back-adjusted away, so trades into it are scored as if nothing "
    "happened."))
def test_real_one_third_crash_on_heavy_volume_is_not_treated_as_a_bonus(raw):
    m, d = raw
    m2 = raw_market()
    p = m2["prices"]
    r = (p["symbol"] == SYM) & (p["date"] >= d[EX_IDX])
    p.loc[r, OHLC] *= 0.67                                  # fraud news: opens 33% lower and stays there
    p.loc[(p["symbol"] == SYM) & (p["date"] == d[EX_IDX]), "volume"] *= 3.0
    p["traded_value"] = p["close"] * p["volume"]
    c = clean(m2, m["corp_actions"])                         # official file: no action for this stock
    gaps = overnight_gaps(c["prices"], SYM)
    assert gaps[d[EX_IDX]] == pytest.approx(np.log(0.67) + overnight_gaps(m["prices"], SYM)[d[EX_IDX]], abs=1e-9)
