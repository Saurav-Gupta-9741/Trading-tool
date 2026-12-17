"""Kit: corporate actions that the splits kit does not cover.

* a 1:1 bonus whose ex-date is also the day of a real crash (fraud news): the adjustment must remove the bonus and
  nothing more, so the crash is neither hidden nor counted twice;
* unusual ratios: a 2:5 bonus (7 shares for 5, ratio 1.4) and a rights-style fractional factor;
* the same official record listed twice in the action file.
"""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import drop_bad_windows
from ce.features.technical import build_features
from ce.labels.triple_barrier import label_panel
from kits.scenarios import KIT_SETTINGS, OHLC, clean, market_dates, overnight_gaps, raw_market, unadjusted_split

S = KIT_SETTINGS
SYM = "STK005"      # a name the synthetic market never splits on its own
EX_IDX = 500
CRASH = 0.6         # opens 40% lower and stays there


@pytest.fixture(scope="module")
def raw():
    m = raw_market()
    return m, market_dates(m)


def _labels(m, sym):
    p = m["prices"][m["prices"]["symbol"] == sym].sort_values("date").reset_index(drop=True)
    f = build_features(p, m["index"], atr_window=S.atr_window)
    lab = label_panel(p, f, S.horizon, S.target_atr, S.stop_atr, S.cost_round_trip)
    lab = drop_bad_windows(p, lab, S.horizon, S.max_overnight_gap)
    lab.loc[lab["bad_window"].astype(bool), ["label", "r_mult", "ret_net", "fwd_ret"]] = np.nan
    return lab.merge(f[["symbol", "date", "atr_pct", "volume_z"]], on=["symbol", "date"]).set_index("date")


def _crashed(m, d):
    """SYM opens 40% lower on d[EX_IDX] and stays there, on 5x its usual volume (a real, confirmed move)."""
    m = raw_market()
    p = m["prices"]
    mine = p["symbol"] == SYM
    after = mine & (p["date"] >= d[EX_IDX])
    usual = p.loc[mine & (p["date"] < d[EX_IDX]), "volume"].tail(20).median()
    p.loc[after, OHLC] *= CRASH
    p.loc[mine & (p["date"] == d[EX_IDX]), "volume"] = 5.0 * usual
    p["traded_value"] = p["close"] * p["volume"]
    return m


def _with(m, rec):
    return pd.concat([m["corp_actions"], rec], ignore_index=True)


def _same(a, b, cols=("label", "r_mult", "ret_net", "fwd_ret", "atr_pct", "volume_z")):
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        assert (np.isnan(x) == np.isnan(y)).all(), c
        assert np.allclose(np.nan_to_num(x), np.nan_to_num(y), rtol=1e-9, atol=1e-12), c


# ---------------------------------------------------------------- bonus on the day of a crash
def test_recorded_bonus_on_crash_day_leaves_exactly_the_crash(raw):
    m, d = raw
    crash = _crashed(m, d)
    both, rec = unadjusted_split(crash, SYM, d[EX_IDX], 2.0)
    raw_gap = overnight_gaps(both["prices"], SYM)[d[EX_IDX]]
    base_gap = overnight_gaps(m["prices"], SYM)[d[EX_IDX]]
    assert raw_gap == pytest.approx(np.log(CRASH / 2) + base_gap)        # raw data shows a 70% fall
    c = clean(both, _with(m, rec))
    gap = overnight_gaps(c["prices"], SYM)[d[EX_IDX]]
    assert gap == pytest.approx(np.log(CRASH) + base_gap, abs=1e-9)    # neither hidden nor doubled
    acts = c["corp_actions"]
    assert ((acts["symbol"] == SYM) & (acts["ex_date"] == d[EX_IDX])).sum() == 1


def test_labels_across_bonus_plus_crash_match_the_crash_alone(raw):
    m, d = raw
    crash = _crashed(m, d)
    both, rec = unadjusted_split(crash, SYM, d[EX_IDX], 2.0)
    lab_both = _labels(clean(both, _with(m, rec)), SYM)
    lab_crash = _labels(clean(crash, m["corp_actions"]), SYM)
    _same(lab_both, lab_crash)
    crossing = lab_both[(lab_both.index >= d[EX_IDX - 10]) & (lab_both.index < d[EX_IDX - 1])]
    assert crossing["label"].notna().all(), "a confirmed crash must be scored"
    into = crossing[crossing["exit_date"] == d[EX_IDX]]          # still open on the ex-date: exit at its open
    assert len(into) >= 3
    assert into["ret_net"].between(-0.47, -0.33).all()          # about -40%, not -70% and not 0
    assert crossing["ret_net"].min() > -0.5


@pytest.mark.xfail(strict=True, reason="BUG (data ambiguity): with no record, a 2:1 bonus on a crash day matches no "
                   "common ratio, so detect_corporate_actions skips it and drop_bad_windows confirms the 70% fall as "
                   "real (heavy volume); trades are booked at about -71% instead of -40% or unscored")
def test_unrecorded_bonus_on_crash_day_is_never_booked_as_the_combined_fall(raw):
    """No record: the 70% raw fall cannot be split into bonus + crash from prices alone. Acceptable outcomes are an
    adjustment that leaves the crash, or leaving the crossing trades unscored; booking -70% is not."""
    m, d = raw
    both, _ = unadjusted_split(_crashed(m, d), SYM, d[EX_IDX], 2.0)
    lab = _labels(clean(both, m["corp_actions"]), SYM)
    crossing = lab[(lab.index >= d[EX_IDX - 10]) & (lab.index < d[EX_IDX - 1])]
    scored = crossing["ret_net"].dropna()
    assert (scored > -0.55).all(), scored.min()


# ---------------------------------------------------------------- unusual ratios
@pytest.mark.parametrize("ratio", [1.4, 13 / 12, 7 / 3])
def test_recorded_unusual_ratio_is_back_adjusted_exactly(raw, ratio):
    m, d = raw
    ms, rec = unadjusted_split(m, SYM, d[EX_IDX], ratio)
    c = clean(ms, _with(m, rec))
    assert overnight_gaps(c["prices"], SYM)[d[EX_IDX]] == pytest.approx(overnight_gaps(m["prices"], SYM)[d[EX_IDX]])
    _same(_labels(c, SYM), _labels(clean(m), SYM))


def test_recorded_ratio_under_the_gap_limit_still_fixes_volume_and_universe_inputs(raw):
    """A 7:5 bonus moves the price by only log(1.4) = 0.34, under the 0.35 bad-print limit, so the record is the only
    thing that keeps it from being scored as a 29% crash. Volume history must be scaled too, so the traded value
    (universe ranking) is continuous."""
    m, d = raw
    ms, rec = unadjusted_split(m, SYM, d[EX_IDX], 1.4)
    c = clean(ms, _with(m, rec))["prices"]
    o = clean(m)["prices"]
    a, b = c[c["symbol"] == SYM].set_index("date"), o[o["symbol"] == SYM].set_index("date")
    before = a.index < d[EX_IDX]
    assert np.allclose(a.loc[before, "volume"] / b.loc[before, "volume"], 1.4)
    assert np.allclose(a["traded_value"], b["traded_value"])


# ---------------------------------------------------------------- duplicated record
def test_same_record_listed_twice_is_applied_once(raw):
    m, d = raw
    ms, rec = unadjusted_split(m, SYM, d[EX_IDX], 2.0)
    c = clean(ms, _with(m, pd.concat([rec, rec], ignore_index=True)))
    assert overnight_gaps(c["prices"], SYM).abs().max() < S.max_overnight_gap
    _same(_labels(c, SYM), _labels(clean(m), SYM))
