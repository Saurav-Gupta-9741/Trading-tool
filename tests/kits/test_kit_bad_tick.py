"""Kit 8: a one-day bad print (10x price) that reverts the next day."""
import numpy as np
import pytest

from ce.backtest.engine import build_panel
from kits.scenarios import KIT_SETTINGS, bad_tick, clean, market_dates, raw_market

S = KIT_SETTINGS
SYM, AT = "STK011", 450


@pytest.fixture(scope="module")
def spiked():
    raw = raw_market()
    d = market_dates(raw)
    m = clean(bad_tick(raw, SYM, d[AT], 10.0), raw["corp_actions"])   # misprint arrives in the raw feed
    p = build_panel(m, S)
    g = p[p["symbol"] == SYM].sort_values("date").reset_index(drop=True)
    j = int(g.index[g["date"] == d[AT]][0])
    return {"m": m, "g": g, "j": j}


def test_bad_tick_is_not_mistaken_for_a_split(spiked):
    acts = spiked["m"]["corp_actions"]
    assert not (acts["symbol"] == SYM).any()


def test_trades_whose_window_crosses_the_tick_are_blanked(spiked):
    g, j = spiked["g"], spiked["j"]
    crossing = g.iloc[j - S.horizon: j + 1]          # windows t+1..t+20 include the spike day or the day after
    for c in ("label", "r_mult", "ret_net", "fwd_ret"):
        assert crossing[c].isna().all(), c
    assert g["label"].iloc[j - S.horizon - 10: j - S.horizon].notna().all()   # untouched just before


def test_features_stay_finite_through_the_tick(spiked):
    g, j = spiked["g"], spiked["j"]
    num = g.iloc[j - 5: j + 30].select_dtypes(include=[np.number])
    assert np.isfinite(num.fillna(0).to_numpy()).all()


def test_atr_after_the_tick_is_contaminated(spiked):
    """Documents the precondition of the xfail below: the 10x print sits inside the next decisions' ATR."""
    g, j = spiked["g"], spiked["j"]
    after = g.iloc[j + 1: j + S.atr_window]
    assert (after["atr_pct"] > 0.5).all()
    assert after["label"].notna().all() and (after["label"] == 0).all()
    assert after["r_mult"].abs().max() < 0.2


@pytest.mark.xfail(strict=True, reason=(
    "BUG ce.backtest.engine.drop_bad_windows (with ce.features.technical.atr): only trades whose forward window "
    "crosses the bad tick are blanked. The tick also sits in the 14-day ATR of the next atr_window-1 decisions "
    "(ATR ~130% of price), so those trades are scored with a stop and target ~10x too wide: guaranteed time-exit "
    "label 0 with tiny r_mult, polluting training labels. Decisions whose ATR window contains an unexplained jump "
    "should be blanked too (or the tick cleaned)."))
def test_trades_sized_off_a_contaminated_atr_are_not_scored(spiked):
    g, j = spiked["g"], spiked["j"]
    assert g.iloc[j + 1: j + S.atr_window]["label"].isna().all()
