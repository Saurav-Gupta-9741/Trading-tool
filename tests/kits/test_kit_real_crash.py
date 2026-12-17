"""Kit: a real single-stock crash (40% overnight on fraud news, stays down, heavy volume) is a move to learn from,
not bad data. Bad prints (a jump that reverts, or one nobody traded) are still blanked."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel, drop_bad_windows
from kits.scenarios import KIT_SETTINGS, bars, clean, market_dates, overnight_gaps, raw_market

S = KIT_SETTINGS
H = 5
N, AT = 60, 30


def _labs(p):
    return pd.DataFrame({"symbol": p["symbol"], "date": p["date"], "label": 1.0, "r_mult": 1.0, "ret_net": 0.0,
                         "fwd_ret": 0.0})


def _gap_bars(after, vol_mult=1.0, vol_days=3):
    """Flat at 100, then from day AT the close follows ``after`` (a value or a per-day array); the gap day opens at
    its own close. Volume is ``vol_mult`` x normal for ``vol_days`` days from AT."""
    c = np.full(N, 100.0)
    c[AT:] = after
    v = np.full(N, 1e6)
    v[AT:AT + vol_days] *= vol_mult
    p = bars(c)
    p["volume"] = v
    p["traded_value"] = p["close"] * v
    return p


def _blanked(p, **kw):
    return drop_bad_windows(p, _labs(p), H, S.max_overnight_gap, **kw)["bad_window"].to_numpy(bool)


def test_crash_that_holds_on_heavy_volume_is_kept():
    p = _gap_bars(60.0, vol_mult=6.0)                       # -51% log gap, stays down, 6x volume
    assert abs(np.log(0.6)) > S.max_overnight_gap           # precondition: the old fixed rule would have blanked it
    assert not _blanked(p, atr_window=S.atr_window).any()


def test_same_jump_that_reverts_is_a_bad_print():
    after = np.full(N - AT, 100.0)
    after[:2] = 60.0                                         # back to 100 two days later
    bad = _blanked(_gap_bars(after, vol_mult=6.0))
    assert bad[AT - H:AT].all() and not bad[:AT - H].any()


def test_jump_that_holds_with_no_volume_reaction_is_a_bad_print():
    bad = _blanked(_gap_bars(60.0, vol_mult=1.0))
    assert bad[AT - H:AT].all() and not bad[:AT - H].any() and not bad[AT:].any()


def test_missed_split_moves_volume_but_not_traded_value():
    """An unrecorded 2:1 split halves the price and doubles volume for good: traded value never reacts."""
    p = _gap_bars(50.0, vol_mult=2.0, vol_days=N)
    assert _blanked(p)[AT - H:AT].all()


def test_partial_bounce_is_still_a_real_move():
    after = np.full(N - AT, 60.0)
    after[1:4] = 70.0                                        # dead-cat bounce, less than most of the way back
    assert not _blanked(_gap_bars(after, vol_mult=5.0)).any()


# ---------------------------------------------------------------- through the whole pipeline
SYM, CRASH = "STK007", 450


@pytest.fixture(scope="module")
def crashed():
    raw = raw_market()
    d = market_dates(raw)
    p = raw["prices"]
    r = (p["symbol"] == SYM) & (p["date"] >= d[CRASH])
    p.loc[r, ["open", "high", "low", "close"]] *= 0.6        # fraud news: opens 40% lower and never recovers
    day = (p["symbol"] == SYM) & p["date"].isin(d[CRASH:CRASH + 3])
    p.loc[day, "volume"] *= 8.0                              # panic selling for three days
    p["traded_value"] = p["close"] * p["volume"]
    m = clean(raw, raw["corp_actions"])
    g = build_panel(m, S)
    g = g[g["symbol"] == SYM].sort_values("date").reset_index(drop=True)
    return {"m": m, "g": g, "j": int(g.index[g["date"] == d[CRASH]][0]), "day": d[CRASH]}


def test_crash_is_not_taken_for_a_split(crashed):
    acts = crashed["m"]["corp_actions"]
    assert not (acts["symbol"] == SYM).any()
    assert overnight_gaps(crashed["m"]["prices"], SYM)[crashed["day"]] < -S.max_overnight_gap


def test_trades_held_into_the_crash_are_scored_as_losses(crashed):
    g, j = crashed["g"], crashed["j"]
    assert g.iloc[j - 3: j]["label"].notna().all()           # no decision near the crash is blanked
    into = g.iloc[j - 3: j - 1]                              # entered before, held through the gap-down
    assert (into["r_mult"] < -1).all() and (into["ret_net"] < -0.3).all()
    assert g.iloc[j + 1: j + S.atr_window]["label"].notna().all()   # after the crash: real, scored decisions
