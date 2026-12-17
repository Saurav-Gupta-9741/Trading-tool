"""AUDIT for backtest/ranked.py.

test_costs_* : confirm the round-trip cost is charged on every buy, every sell at a rebalance, forced (delisted)
               exits and the final liquidation (expected to PASS).
test_halted_holding_is_not_sold_at_a_stale_close : expected to FAIL (low severity). At a rebalance a held stock with
               no bar that day is valued and SOLD at the previous close (px falls back to C[t-1]), although it could
               not trade; if it resumes lower (suspension before bad news) the loss is dodged.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from ce.backtest.ranked import simulate_ranked
from ce.config import SETTINGS

S = replace(SETTINGS, rank_n=1, rank_every=2, rank_buffer=1.0, capital=1_000_000.0, cost_round_trip=0.004)
D = pd.bdate_range("2022-01-03", periods=12)


def _flat_prices(syms=("A", "B"), drop=None):
    rows = [{"date": d, "symbol": s, "open": 100.0, "close": 100.0} for d in D for s in syms]
    p = pd.DataFrame(rows)
    if drop:
        for s, i in drop:
            p = p[~((p["symbol"] == s) & (p["date"] == D[i]))]
    return p


def _oos(scores):  # scores: {day_index: {sym: score}}
    return pd.DataFrame([{"date": D[i], "symbol": s, "fwd_mid": v} for i, m in scores.items() for s, v in m.items()])


def test_costs_full_round_trip_on_every_swap_and_final_sale():
    # decisions on days 0,2,4,6: A, B, A, B on top -> 4 buys, 3 swap sells, 1 final sale = 8 legs at h = 0.2% each
    sc = {0: {"A": 1, "B": 0}, 2: {"A": 0, "B": 1}, 4: {"A": 1, "B": 0}, 6: {"A": 0, "B": 1}}
    eq, tr, st = simulate_ranked(_oos(sc), _flat_prices(), S)
    assert len(tr) == 8
    assert abs(eq.iloc[-1] / S.capital - (1 - 0.002) ** 8) < 1e-4, eq.iloc[-1]


def test_costs_charged_on_delisted_exit():
    sc = {0: {"A": 1, "B": 0}, 2: {"A": 1, "B": 0}, 4: {"A": 1, "B": 0}}
    p = _flat_prices()
    p = p[~((p["symbol"] == "A") & (p["date"] > D[5]))]          # A stops trading after day 5
    eq, tr, st = simulate_ranked(_oos(sc), p, S)
    assert (tr["reason"] == "delisted").any()
    assert abs(eq.iloc[-1] / S.capital - (1 - 0.002) ** 2) < 1e-4, eq.iloc[-1]


def test_halted_holding_is_not_sold_at_a_stale_close():
    sc = {0: {"A": 1, "B": 0}, 2: {"A": 0, "B": 1}}
    p = _flat_prices(drop=[("A", 3)])                            # A has no bar on day 3 (the rebalance day)
    p.loc[(p["symbol"] == "A") & (p["date"] >= D[4]), ["open", "close"]] = 50.0   # resumes 50% lower
    eq, tr, st = simulate_ranked(_oos(sc), p, S)
    stale = tr[(tr["symbol"] == "A") & (tr["side"] == "sell") & (tr["date"] == D[3])]
    assert stale.empty, stale[["date", "symbol", "price", "reason"]].to_dict("records")


def test_delisted_holding_is_still_sold_at_its_last_close():
    """The halt fix must not trap a stock that stopped trading for good: it is sold on its last bar."""
    import numpy as np
    from ce.backtest.ranked import _engine
    T, N = 30, 2
    O = np.full((T, N), 100.0); C = np.full((T, N), 100.0)
    O[10:, 0] = np.nan; C[10:, 0] = 90.0            # stock 0 delists after day 9 (closes forward-filled)
    C[9, 0] = 90.0
    last_bar = np.array([9, T - 1])
    plan = {1: (lambda held: [0, 1]), 20: (lambda held: [1])}
    eq, trades, _, _ = _engine(list(range(T)), ["A", "B"], O, C, last_bar, plan, 1000.0, 0.0)
    sold = trades[(trades["symbol"] == "A") & (trades["side"] == "sell")]
    assert len(sold) == 1 and sold["date"].iloc[0] <= 10
