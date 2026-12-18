"""Ranked paper portfolio: top-n by predicted forward return, no look-ahead, buffer, costs, delistings."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest.ranked import simulate_ranked
from ce.config import SETTINGS

S = replace(SETTINGS, rank_n=1, rank_every=20, rank_buffer=2.0, cost_round_trip=0.004)
DAYS = pd.bdate_range("2024-01-01", periods=60)


def _prices(syms, price=100.0, days=DAYS):
    return pd.DataFrame([{"date": d, "symbol": sy, "open": price, "high": price, "low": price, "close": price}
                         for d in days for sy in syms])


def _oos(scores: dict, days=DAYS):
    """scores: symbol -> score (constant) or callable(day_index) -> score."""
    rows = []
    for i, d in enumerate(days):
        for sy, v in scores.items():
            rows.append({"date": d, "symbol": sy, "fwd_mid": v(i) if callable(v) else v, "p_primary": 0.5,
                         "candidate": False, "level": "NO TRADE"})
    return pd.DataFrame(rows)


def test_equity_starts_at_capital_and_flat_prices_lose_only_costs():
    px = _prices(["A", "B", "C"])
    eq, trades, st = simulate_ranked(_oos({"A": 0.05, "B": 0.01, "C": -0.02}), px, S)
    assert eq.iloc[0] == pytest.approx(S.capital)
    assert eq.notna().all()
    assert trades.loc[trades["side"] == "buy", "symbol"].unique().tolist() == ["A"]
    # one buy and one final sale of the same name: a full round trip
    assert st["total_return"] == pytest.approx(-S.cost_round_trip, abs=1e-4)
    eq0, _, st0 = simulate_ranked(_oos({"A": 0.05, "B": 0.01, "C": -0.02}), px, S, cost=0.0)
    assert st0["total_return"] == pytest.approx(0.0, abs=1e-12)
    assert st0["universe_eq"]["total_return"] == pytest.approx(0.0, abs=1e-12)


def test_no_lookahead_jump_on_decision_close_not_captured():
    px = _prices(["A", "B"])
    t = DAYS[0]
    # A jumps 50% at the close of the decision day and stays there; entry is at the next open (already 150)
    m = (px["symbol"] == "A") & (px["date"] >= t)
    px.loc[m & (px["date"] > t), ["open", "high", "low", "close"]] = 150.0
    px.loc[m & (px["date"] == t), ["close", "high"]] = 150.0
    eq, trades, st = simulate_ranked(_oos({"A": 0.05, "B": 0.0}), px, S, cost=0.0)
    assert eq.loc[t] == pytest.approx(S.capital)          # nothing held on the decision day
    buy = trades[trades["side"] == "buy"].iloc[0]
    assert buy["date"] == DAYS[1] and buy["price"] == pytest.approx(150.0)
    assert st["total_return"] == pytest.approx(0.0, abs=1e-12)


def test_buffer_cuts_turnover():
    rng = np.random.default_rng(0)
    syms = [f"S{i:02d}" for i in range(30)]
    days = pd.bdate_range("2024-01-01", periods=200)
    base = rng.normal(size=30)
    noise = rng.normal(size=(len(days), 30))
    scores = {sy: (lambda i, k=k: base[k] + 1.5 * noise[i, k]) for k, sy in enumerate(syms)}
    oos, px = _oos(scores, days), _prices(syms, days=days)
    s = replace(S, rank_n=5, rank_every=10)
    _, _, b2 = simulate_ranked(oos, px, s, buffer=2.0)
    _, _, b1 = simulate_ranked(oos, px, s, buffer=1.0)
    assert b2["n_rebalances"] == b1["n_rebalances"] > 5
    assert b2["avg_turnover"] < b1["avg_turnover"]
    assert b2["avg_names_replaced"] < b1["avg_names_replaced"]


def test_costs_reduce_returns():
    syms = [f"S{i}" for i in range(8)]
    days = pd.bdate_range("2024-01-01", periods=120)
    px = _prices(syms, days=days)
    px["close"] = px["open"] = 100.0 * (1 + 0.001 * np.arange(len(px)) / len(syms))  # gentle drift
    scores = {sy: (lambda i, k=k: ((i // 20) + k) % 8) for k, sy in enumerate(syms)}  # rotating leaders
    s = replace(S, rank_n=2, rank_buffer=1.0)
    _, _, c0 = simulate_ranked(_oos(scores, days), px, s, cost=0.0)
    _, _, c1 = simulate_ranked(_oos(scores, days), px, s, cost=0.01)
    assert c1["total_return"] < c0["total_return"]
    assert c1["universe_eq"]["total_return"] < c0["universe_eq"]["total_return"]


def test_delisted_stock_sold_at_last_close():
    px = _prices(["A", "B"])
    last = DAYS[10]
    px = px[~((px["symbol"] == "A") & (px["date"] > last))].copy()
    px.loc[(px["symbol"] == "A") & (px["date"] == last), "close"] = 120.0
    oos = _oos({"A": 0.05, "B": 0.0})
    oos = oos[~((oos["symbol"] == "A") & (oos["date"] > last))]
    eq, trades, st = simulate_ranked(oos, px, S, cost=0.0)
    d = trades[trades["reason"] == "delisted"]
    assert d["symbol"].tolist() == ["A"] and d["date"].iloc[0] == last and d["price"].iloc[0] == pytest.approx(120.0)
    assert eq.notna().all()
    assert eq.loc[last:].iloc[1:].eq(eq.loc[last]).all()  # cash until the next rebalance, then flat B
    assert eq.iloc[-1] == pytest.approx(S.capital * 1.2)


def test_index_benchmark_and_excess():
    px = _prices(["A", "B"])
    idx = pd.Series(np.linspace(100, 110, len(DAYS)), index=DAYS)
    _, _, st = simulate_ranked(_oos({"A": 0.05, "B": 0.0}), px, S, cost=0.0, index=idx)
    assert st["index"]["total_return"] > 0
    assert st["excess_cagr_vs_index"] == pytest.approx(st["cagr"] - st["index"]["cagr"])


def test_risk_split_separates_beta_from_alpha():
    import numpy as np
    import pandas as pd
    from ce.backtest.ranked import risk_split

    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", periods=1000)
    m = rng.normal(0.0004, 0.01, len(idx))
    bench = pd.Series(100 * np.cumprod(1 + m), idx)
    eq = pd.Series(100 * np.cumprod(1 + 1.5 * m + rng.normal(0, 0.002, len(idx))), idx)
    out = risk_split(eq, bench)
    assert abs(out["beta"] - 1.5) < 0.05 and abs(out["alpha_t"]) < 3


def test_regime_filter_holds_cash_when_index_is_below_its_average():
    import numpy as np
    import pandas as pd
    from dataclasses import replace
    from ce.backtest.ranked import simulate_ranked
    from ce.config import SETTINGS
    days = pd.bdate_range("2020-01-01", periods=120)
    syms = [f"S{i}" for i in range(12)]
    prices = pd.DataFrame([{"date": d, "symbol": s, "open": 100.0 * (0.99 ** k), "close": 100.0 * (0.99 ** k)}
                           for k, d in enumerate(days) for s in syms])
    oos = pd.DataFrame([{"date": d, "symbol": s, "fwd_mid": i * 0.01, "idx_above_ma200": 0.0}
                        for d in days for i, s in enumerate(syms)])
    s = replace(SETTINGS, capital=1000.0)
    eq_off, tr_off, st_off = simulate_ranked(oos, prices, s, regime=True)
    eq_on, _, _ = simulate_ranked(oos, prices, s, regime=False)
    assert st_off["risk_off_rebalances"] == st_off["n_rebalances"] and len(tr_off) == 0
    assert eq_off.iloc[-1] == 1000.0 and eq_on.iloc[-1] < 1000.0


def test_thin_tail_dates_are_not_decision_dates():
    # at the end of a research window only a dying stock may still have a scored row: the book must not pile into it
    days = DAYS
    px = _prices(["A", "B", "C"])
    px.loc[(px["symbol"] == "C") & (px["date"] >= days[45]), ["open", "high", "low", "close"]] = 10.0
    o = _oos({"A": 0.01, "B": 0.02, "C": 0.03})
    o = o[(o["date"] < days[40]) | (o["symbol"] == "C")]           # only C is scored after day 40
    s3 = replace(S, rank_n=3)
    _, tr_on, st_on = simulate_ranked(o, px, s3)
    _, tr_off, st_off = simulate_ranked(o, px, s3, min_coverage=0.0)
    assert st_on["thin_dates_skipped"] == 20 and st_off["thin_dates_skipped"] == 0
    assert st_off["universe_eq"]["total_return"] < st_on["universe_eq"]["total_return"]
    assert st_on["n_rebalances"] == 2
