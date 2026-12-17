"""Kit: a stock gaps from 100 to near zero (0.10, then 0.05, the smallest NSE tick) on huge volume and is delisted a
few days later, while the market trades on. The loss on a trade is at most what was paid for it (price plus the
entry half of the cost); the cost is still charged; nothing goes negative or infinite."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import drop_bad_windows
from ce.backtest.portfolio import simulate
from ce.backtest.ranked import simulate_ranked
from ce.features.technical import atr
from ce.labels.triple_barrier import label_panel
from kits.scenarios import KIT_SETTINGS, bars, flat_bars

S = KIT_SETTINGS
COST = S.cost_round_trip
H = COST / 2
N, CRASH, LAST, DEC = 160, 90, 94, 85


def _market():
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))
    o = np.r_[100.0, c[:-1]]
    alive = bars(c, o, np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996, symbol="ALIVE")
    pen = flat_bars(LAST + 1, symbol="PENNY")
    pen.loc[CRASH, ["open", "high", "low", "close", "volume"]] = [0.10, 0.12, 0.05, 0.05, 2e7]
    pen.loc[CRASH + 1:, ["open", "high", "low", "close", "volume"]] = [0.05, 0.06, 0.05, 0.05, 1e7]
    p = pd.concat([alive, pen], ignore_index=True)
    p["traded_value"] = p["close"] * p["volume"]
    return p


@pytest.fixture(scope="module")
def kit():
    p = _market()
    feats = pd.concat([pd.DataFrame({"symbol": g["symbol"], "date": g["date"], "atr": atr(g, S.atr_window)})
                       for _, g in p.groupby("symbol")], ignore_index=True)
    lab = label_panel(p, feats, S.horizon, S.target_atr, S.stop_atr, COST)
    pen = lab[lab["symbol"] == "PENNY"].reset_index(drop=True)
    return {"p": p, "lab": lab, "pen": pen, "dates": p.loc[p["symbol"] == "PENNY", "date"].reset_index(drop=True)}


def test_trade_into_the_wipeout_exits_at_the_gap_open_and_is_bounded(kit):
    r = kit["pen"].iloc[DEC]
    assert r["entry"] == 100.0 and r["exit"] == 0.10 and r["label"] == 0
    assert r["exit_date"] == kit["dates"][CRASH]
    assert -1 - COST <= r["ret_net"] < -0.99                   # never worse than the whole stake plus the full cost
    assert np.isfinite(r["r_mult"])


def test_label_loss_is_capped_at_what_was_paid(kit):
    r = kit["pen"].iloc[DEC]
    paid = 1 + COST / 2                                          # price plus the entry half of the cost, per rupee
    assert r["ret_net"] >= -paid
    assert r["ret_net"] == pytest.approx(r["exit"] * (1 - COST / 2) / r["entry"] - paid)


def test_trades_in_the_last_days_close_at_the_last_price(kit):
    g = kit["pen"]
    tail = g.iloc[CRASH: LAST]                                   # decisions after the wipeout, before the last print
    assert tail["label"].notna().all()
    assert (tail["exit"] == 0.05).all() and (tail["exit_date"] <= kit["dates"][LAST]).all()
    assert np.allclose(tail["ret_net"], 0.05 * (1 - COST / 2) / tail["entry"] - 1 - COST / 2)
    assert np.isnan(g["label"].iloc[LAST])


def test_wipeout_on_huge_volume_is_a_real_move_not_a_bad_print(kit):
    lab = drop_bad_windows(kit["p"], kit["lab"], S.horizon, S.max_overnight_gap)
    g = lab[lab["symbol"] == "PENNY"].reset_index(drop=True)
    assert not g["bad_window"].iloc[CRASH - S.horizon: CRASH].any()


def test_paper_portfolio_loss_is_at_most_the_cost_basis(kit):
    r = kit["pen"].iloc[DEC]
    sig = pd.DataFrame({"symbol": ["PENNY"], "date": [r["date"]], "level": ["HIGH"], "prob": [0.7],
                        "entry_date": [r["entry_date"]], "exit_date": [r["exit_date"]], "entry": [r["entry"]],
                        "exit": [r["exit"]], "atr": [1.0], "sector": ["S"], "vix_pct": [0.5], "label": [0]})
    p = kit["p"]
    closes = p.pivot_table(index="date", columns="symbol", values="close").sort_index().ffill()
    eq, tr = simulate(sig, closes, S, prices=p)
    t = tr.iloc[0]
    basis = t["shares"] * 100 * (1 + H)
    assert t["pnl"] == pytest.approx(t["shares"] * 0.10 * (1 - H) - basis)   # exit cost still charged
    assert -basis <= t["pnl"] < -0.99 * basis
    assert -1 <= t["ret_trade"] < -0.99
    assert (eq["equity"] > 0).all()
    assert eq["equity"].iloc[-1] == pytest.approx(S.capital + t["pnl"])


def test_ranked_portfolio_sells_the_wipeout_at_its_last_close_and_stays_positive(kit):
    p, d = kit["p"], kit["dates"]
    s = replace(S, rank_n=1, rank_buffer=1.0, capital=1_000_000.0)
    oos = pd.DataFrame({"date": [d[80], d[80]], "symbol": ["PENNY", "ALIVE"], "fwd_mid": [1.0, 0.0]})
    eq, tr, _ = simulate_ranked(oos, p, s, every=100)
    gone = tr[(tr["symbol"] == "PENNY") & (tr["reason"] == "delisted")]
    assert len(gone) == 1 and gone["price"].iloc[0] == 0.05 and gone["date"].iloc[0] == d[LAST]
    assert gone["cost"].iloc[0] == pytest.approx(gone["value"].iloc[0] * H)
    assert (eq > 0).all()
    assert eq.iloc[-1] == pytest.approx(s.capital / (1 + H) * (0.05 / 100) * (1 - H))
