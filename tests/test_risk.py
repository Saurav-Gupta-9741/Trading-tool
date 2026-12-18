"""Risk layer (plan section 10): sizing, VIX pause, sector cap, max positions, results blackout, costs."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.portfolio import simulate
from ce.config import SETTINGS
from ce.risk.filters import near_results, results_blackout, sector_full, vix_paused
from ce.risk.sizing import shares_for_risk

S = SETTINGS
DAYS = pd.bdate_range("2024-01-01", periods=40)


def _signals(n, sectors=None, vix=0.5, day=0, hold=10, entry=100.0, exit_=100.0, atr=10.0):
    sectors = sectors or [f"S{i}" for i in range(n)]
    return pd.DataFrame({
        "symbol": [f"X{i}" for i in range(n)], "date": DAYS[day], "level": "HIGH", "prob": np.linspace(0.9, 0.5, n),
        "entry_date": DAYS[day + 1], "exit_date": DAYS[day + 1 + hold], "entry": entry, "exit": exit_, "atr": atr,
        "sector": sectors, "vix_pct": vix, "label": 1})


def _closes(sig, price=100.0):
    return pd.DataFrame(price, index=DAYS, columns=sorted(sig["symbol"].unique()))


def test_sizing_risks_one_percent_and_caps_notional():
    # stop 2 away, 1% of 1,000,000 = 10,000 risk -> 5,000 shares, but 20% notional cap -> 2,000 shares at 100
    assert shares_for_risk(1_000_000, 100, 98) == 2000
    # wide stop: risk binds (10,000 / 20 = 500 shares)
    assert shares_for_risk(1_000_000, 100, 80) == 500
    assert shares_for_risk(1_000_000, 100, 101) == 0  # stop above entry is not a long trade


def test_simple_filters():
    assert vix_paused(0.95) and not vix_paused(0.5) and not vix_paused(float("nan"))
    assert sector_full(["BANK", "BANK"], "BANK") and not sector_full(["BANK"], "BANK")


@pytest.mark.parametrize("res_day, expected", [("2024-01-05", True),   # results on the decision day itself
                                               ("2024-01-08", True),   # next trading day (over a weekend)
                                               ("2024-01-09", True),   # second trading day
                                               ("2024-01-10", False),  # third trading day: outside the window
                                               ("2024-01-04", False)])  # already past
def test_results_blackout_window(res_day, expected):
    cal = pd.DataFrame({"symbol": ["ABC"], "date": [pd.Timestamp(res_day)]})
    assert near_results("ABC", pd.Timestamp("2024-01-05"), cal, days=2) is expected
    assert near_results("XYZ", pd.Timestamp("2024-01-05"), cal, days=2) is False


def test_results_blackout_vectorised_keeps_row_order():
    rows = pd.DataFrame({"symbol": ["A", "B", "A", "C"], "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-02-01", "2024-01-02"])})
    cal = pd.DataFrame({"symbol": ["A", "A", "C"], "date": pd.to_datetime(["2024-01-03", "2024-06-01", "2023-12-01"])})
    assert results_blackout(rows, cal).tolist() == [True, False, False, False]
    assert not results_blackout(rows, None).any()


def test_cash_limits_positions_when_each_is_large():
    # tight stops: each position hits the 20% notional cap, so cash runs out after 5
    sig = _signals(12, atr=2.0)
    eq, _ = simulate(sig, _closes(sig), S)
    assert eq["open_positions"].max() == 5


def test_max_positions():
    sig = _signals(12)  # 10-point stop -> 1% risk is 1,000 shares = 10% of equity each
    eq, trades = simulate(sig, _closes(sig), S)
    assert eq["open_positions"].max() == S.max_positions == 8
    assert len(trades) == 8
    assert set(trades["symbol"]) == {f"X{i}" for i in range(8)}  # highest odds first


def test_max_two_per_sector():
    sig = _signals(6, sectors=["BANK"] * 4 + ["IT"] * 2)
    _, trades = simulate(sig, _closes(sig), S)
    assert trades.groupby(sig.set_index("symbol").loc[trades["symbol"], "sector"].to_numpy()).size().max() == 2
    assert len(trades) == 4


def test_vix_pause_blocks_new_entries():
    sig = _signals(3, vix=0.95)
    eq, trades = simulate(sig, _closes(sig), S)
    assert trades.empty and eq["open_positions"].max() == 0


def test_results_calendar_skips_signal_in_simulator():
    sig = _signals(3)
    cal = pd.DataFrame({"symbol": ["X0"], "date": [DAYS[1]]})
    _, trades = simulate(sig, _closes(sig), S, results_calendar=cal)
    assert "X0" not in set(trades["symbol"]) and len(trades) == 2


def test_flat_trade_loses_exactly_the_round_trip_cost():
    sig = _signals(1)
    s = replace(S, cost_round_trip=0.003)
    eq, trades = simulate(sig, _closes(sig), s)
    t = trades.iloc[0]
    assert t["ret_trade"] == pytest.approx((1 - 0.0015) / (1 + 0.0015) - 1, rel=1e-9)
    assert eq["equity"].iloc[-1] < s.capital


def test_unknown_sector_is_not_one_shared_sector():
    # India's sector map holds only TODAY's Nifty 100: "UNKNOWN" marks stocks that did not make the index later. Capping
    # them together at max_per_sector would steer the book to future index members (a look-ahead); unknown = no cap
    sig = _signals(5, sectors=["UNKNOWN"] * 4 + ["BANK"])
    _, trades = simulate(sig, _closes(sig), S)
    assert len(trades) == 5
