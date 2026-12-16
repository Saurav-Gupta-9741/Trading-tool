"""Kit 3: a market-wide crash (~35% in 15 trading days, gap-down opens, VIX spike, heavy volume)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from ce.backtest.portfolio import simulate
from kits.scenarios import KIT_SETTINGS, clean, inject_crash, market_dates, numeric_inf_cols, raw_market

S = KIT_SETTINGS
CRASH_AT = 600   # trading-day index of the first crash day (well after the 250-day VIX warm-up)
DAYS = 15


@pytest.fixture(scope="module")
def crash():
    base = clean(raw_market())
    d = market_dates(base)
    m = inject_crash(base, d[CRASH_AT], days=DAYS, total=0.35)
    return {"m": m, "d": d, "panel": build_panel(m, S), "base_panel": build_panel(base, S)}


def _between(panel, d, i, j):
    return panel[panel["date"].isin(d[i:j])]


def test_injected_crash_is_the_size_asked_for(crash):
    ix = crash["m"]["index"].set_index("date")["close"]
    d = crash["d"]
    fall = ix[d[CRASH_AT + DAYS - 1]] / ix[d[CRASH_AT - 1]]
    base_ix = clean(raw_market())["index"].set_index("date")["close"]
    base_fall = base_ix[d[CRASH_AT + DAYS - 1]] / base_ix[d[CRASH_AT - 1]]
    assert fall / base_fall == pytest.approx(0.65, rel=1e-9)


def test_features_stay_finite_through_the_crash(crash):
    assert numeric_inf_cols(crash["panel"]) == []


def test_trades_entered_into_the_crash_are_mostly_stopped_out(crash):
    w = _between(crash["panel"], crash["d"], CRASH_AT - 1, CRASH_AT + DAYS - 5)
    w = w[w["in_universe"]]
    assert len(w) >= 50
    assert w["label"].notna().mean() > 0.95, "real crash gaps (~2-3%) must not be blanked as bad data"
    assert w["label"].mean() < 0.1
    assert w["ret_net"].mean() < -0.02
    base = _between(crash["base_panel"], crash["d"], CRASH_AT - 1, CRASH_AT + DAYS - 5)
    base = base[base["in_universe"]]
    assert w["ret_net"].mean() < base["ret_net"].mean()
    assert w["r_mult"].mean() < min(base["r_mult"].mean(), -1.0)  # gap-downs push losses past the 1R stop


def test_volatility_measures_rise_in_the_crash(crash):
    p, d = crash["panel"], crash["d"]
    before = _between(p, d, CRASH_AT - 60, CRASH_AT)
    during = _between(p, d, CRASH_AT + 5, CRASH_AT + DAYS)
    assert during["vix_pct"].mean() > 0.9
    assert during["vix_pct"].mean() > before["vix_pct"].mean() + 0.2
    end = _between(p, d, CRASH_AT + DAYS - 1, CRASH_AT + DAYS)
    assert end["vol_20"].median() > 1.3 * before["vol_20"].median()
    assert end["idx_ret_20"].iloc[0] < -0.3


def _signals(rows):
    sig = rows.dropna(subset=["label", "exit_date", "atr"]).copy()
    sig["level"], sig["prob"] = "HIGH", 0.6
    return sig


def test_vix_pause_blocks_new_entries_in_the_crash(crash):
    p, d = crash["panel"], crash["d"]
    rows = _between(p, d, CRASH_AT, CRASH_AT + DAYS)
    rows = rows[rows["in_universe"] & (rows["vix_pct"] > S.vix_pause_pct)]
    sig = _signals(rows)
    assert len(sig) >= 30
    closes = crash["m"]["prices"].pivot(index="date", columns="symbol", values="close")
    eq, trades = simulate(sig, closes, S)
    assert trades.empty and eq["open_positions"].max() == 0
    assert eq["equity"].iloc[-1] == pytest.approx(S.capital)
    # control: the same signals with a calm VIX would have traded, so the pause is what blocked them
    _, t2 = simulate(sig.assign(vix_pct=0.5), closes, S)
    assert len(t2) > 0
    # and pausing is strictly better here than trading into the crash
    assert t2["pnl"].sum() < 0


def test_paper_portfolio_survives_crash_with_open_positions(crash):
    """Positions opened before the crash are marked down through it and closed at their recorded exits:
    equity stays finite and positive, and the loss is limited by stops and position caps."""
    p, d = crash["panel"], crash["d"]
    rows = _between(p, d, CRASH_AT - 6, CRASH_AT - 1)
    rows = rows[rows["in_universe"]]
    sig = _signals(rows)
    closes = crash["m"]["prices"].pivot(index="date", columns="symbol", values="close")
    eq, trades = simulate(sig, closes, replace(S, vix_pause_pct=1.01))
    assert len(trades) > 0 and np.isfinite(eq["equity"]).all()
    assert eq["equity"].min() > 0.75 * S.capital
