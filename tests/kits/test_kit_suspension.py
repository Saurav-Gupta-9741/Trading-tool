"""Kit: a stock is suspended for weeks while a trade is open, then resumes far lower (fraud, default, regulator).

Quiet stock at 100 (range +-0.5, so ATR 1: stop 99, target 102). Decision at the close of day 30, entry at the open
of day 31. The stock has no bars on market days 35..59 (25 trading days) and reopens at 50 on heavy volume, staying
there. The market (a second, quiet stock) trades throughout. The label and both paper portfolios must book the real
loss at the reopening price, not the last pre-halt price, and must not book anything during the halt.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import drop_bad_windows
from ce.backtest.portfolio import simulate
from ce.backtest.ranked import simulate_ranked
from ce.features.technical import atr
from ce.labels.triple_barrier import label_panel, triple_barrier
from kits.scenarios import KIT_SETTINGS, flat_bars

S = KIT_SETTINGS
N, DEC, HALT0, HALT_N, LOW = 90, 30, 35, 25, 50.0
COST = S.cost_round_trip


def _market():
    ok = flat_bars(N, symbol="OK")
    sus = flat_bars(N, symbol="SUS")
    after = np.arange(N) >= HALT0 + HALT_N
    sus.loc[after, ["open", "close"]] = LOW
    sus.loc[after, "high"], sus.loc[after, "low"] = LOW + 0.5, LOW - 0.5
    sus.loc[after, "volume"] = 3e6                                  # selling stays heavy after the reopening
    sus.loc[HALT0 + HALT_N, "volume"] = 5e6
    sus = sus[(np.arange(N) < HALT0) | after].reset_index(drop=True)  # suspended: no bars at all
    p = pd.concat([ok, sus], ignore_index=True)
    p["traded_value"] = p["close"] * p["volume"]
    return p, ok["date"]


@pytest.fixture(scope="module")
def mk():
    p, dates = _market()
    feats = pd.concat([pd.DataFrame({"symbol": g["symbol"], "date": g["date"], "atr": atr(g, S.atr_window)})
                       for _, g in p.groupby("symbol")], ignore_index=True)
    lab = label_panel(p, feats, S.horizon, S.target_atr, S.stop_atr, COST)
    lab = drop_bad_windows(p, lab, S.horizon, S.max_overnight_gap)
    return p, dates, feats, lab


def _row(lab, sym, date):
    return lab[(lab["symbol"] == sym) & (lab["date"] == date)].iloc[0]


def test_label_books_the_reopening_price_not_the_pre_halt_price(mk):
    p, dates, _, lab = mk
    r = _row(lab, "SUS", dates[DEC])
    assert r["entry"] == 100.0 and r["entry_date"] == dates[DEC + 1]
    assert r["exit"] == LOW and r["exit_date"] == dates[HALT0 + HALT_N]
    assert r["label"] == 0
    assert r["ret_net"] == pytest.approx(LOW * (1 - COST / 2) / 100 - 1 - COST / 2)
    assert r["hold_days"] == HALT0 - DEC                       # counted in the stock's own trading days
    assert r["r_mult"] < -40                                    # far worse than the 1R the stop promised


def test_every_trade_open_across_the_halt_is_scored_at_the_reopening(mk):
    p, dates, _, lab = mk
    g = lab[lab["symbol"] == "SUS"].set_index("date")
    crossing = g.loc[dates[S.atr_window]:dates[HALT0 - 1]]
    crossing = crossing[crossing.index >= dates[HALT0 - S.horizon]]
    assert len(crossing) and crossing["label"].notna().all()
    # the last pre-halt decision buys at the reopening open itself (its entry day), so it starts at 50
    last = crossing.iloc[-1]
    assert last["entry"] == LOW and last["entry_date"] == dates[HALT0 + HALT_N]
    rest = crossing.iloc[:-1]
    assert (rest["exit"] == LOW).all() and (rest["exit_date"] == dates[HALT0 + HALT_N]).all()


def test_reopening_gap_on_heavy_volume_is_a_real_move_not_a_bad_print(mk):
    _, dates, _, lab = mk
    g = lab[lab["symbol"] == "SUS"].set_index("date")
    assert not g.loc[dates[HALT0 - S.horizon]:dates[HALT0 - 1], "bad_window"].any()


def _signal(lab, dates):
    r = _row(lab, "SUS", dates[DEC])
    return pd.DataFrame({"symbol": ["SUS"], "date": [r["date"]], "level": ["HIGH"], "prob": [0.7],
                         "entry_date": [r["entry_date"]], "exit_date": [r["exit_date"]], "entry": [r["entry"]],
                         "exit": [r["exit"]], "atr": [1.0], "sector": ["S"], "vix_pct": [0.5], "label": [r["label"]]})


def test_paper_portfolio_books_real_loss_and_holds_value_through_the_halt(mk):
    p, dates, _, lab = mk
    closes = p.pivot_table(index="date", columns="symbol", values="close").sort_index().ffill()  # as report.py
    sig = _signal(lab, dates)
    for kw in ({}, {"prices": p}):
        eq, tr = simulate(sig, closes, S, **kw)
        t = tr.iloc[0]
        assert t["exit"] == LOW and t["exit_date"] == dates[HALT0 + HALT_N]
        sh = t["shares"]
        assert t["pnl"] == pytest.approx(sh * LOW * (1 - COST / 2) - sh * 100 * (1 + COST / 2))
        # during the suspension the position is still worth its last price: nothing booked, nothing vanished
        held = eq.loc[dates[HALT0]:dates[HALT0 + HALT_N - 1], "equity"]
        assert np.allclose(held, S.capital - sh * 100 * COST / 2)
        assert eq["equity"].iloc[-1] == pytest.approx(S.capital + t["pnl"])


def _oos(rows):
    return pd.DataFrame([{"date": d, "symbol": s, "fwd_mid": v} for d, m in rows for s, v in m.items()])


def test_ranked_portfolio_books_real_loss_through_the_halt(mk):
    p, dates, _, _ = mk
    s = replace(S, rank_n=1, rank_buffer=1.0, capital=1_000_000.0)
    eq, tr, _ = simulate_ranked(_oos([(dates[DEC], {"SUS": 1.0, "OK": 0.0})]), p, s, every=200)
    h = COST / 2
    assert not ((tr["symbol"] == "SUS") & (tr["side"] == "sell") & (tr["date"] < dates[HALT0 + HALT_N])).any()
    during = eq.loc[dates[HALT0]:dates[HALT0 + HALT_N - 1]]
    bought = s.capital / (1 + h)                                 # all-in buy, half the round trip on top
    assert np.allclose(during, bought)                          # marked at the last close, no early booking
    assert eq.iloc[-1] == pytest.approx(bought * (LOW / 100) * (1 - h))


def test_ranked_rebalance_during_halt_cannot_sell_at_the_stale_price(mk):
    p, dates, _, _ = mk
    s = replace(S, rank_n=1, rank_buffer=1.0, capital=1_000_000.0)
    # rebalances on days 31 (buy SUS), 41 (mid-halt: SUS drops out) and 71 (after the reopening)
    oos = _oos([(dates[DEC], {"SUS": 1.0, "OK": 0.0}), (dates[DEC + 10], {"SUS": 0.0, "OK": 1.0}),
                (dates[DEC + 40], {"SUS": 0.0, "OK": 1.0})])
    eq, tr, _ = simulate_ranked(oos, p, s, every=10)
    sells = tr[(tr["symbol"] == "SUS") & (tr["side"] == "sell")]
    assert len(sells) and (sells["price"] <= LOW + 0.5).all()
    assert (sells["date"] >= dates[HALT0 + HALT_N]).all()
    assert eq.iloc[-1] < s.capital * 0.6
