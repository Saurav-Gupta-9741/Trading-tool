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


def test_momentum_blend_ranks_by_average_percentile():
    # A has the best score but the worst momentum; B is second on score and best on momentum:
    # blended percentiles A 0.625, B 0.875, C and D 0.5, so the blend picks B and score alone picks A
    oos = _oos({"A": 0.05, "B": 0.04, "C": 0.0, "D": -0.01})
    oos["mom_12_1"] = oos["symbol"].map({"A": -0.5, "B": 0.9, "C": 0.4, "D": 0.5})
    px = _prices(["A", "B", "C", "D"])
    _, tr_b, st_b = simulate_ranked(oos, px, S, blend="mom_12_1")
    _, tr_s, st_s = simulate_ranked(oos, px, S, blend="")
    assert tr_b.loc[tr_b["side"] == "buy", "symbol"].unique().tolist() == ["B"]
    assert tr_s.loc[tr_s["side"] == "buy", "symbol"].unique().tolist() == ["A"]
    assert st_b["blend"] == "mom_12_1" and st_s["blend"] == "" and st_b["score"] == "fwd_mid"
    # a missing column turns the blend off rather than failing
    _, tr_m, st_m = simulate_ranked(oos.drop(columns="mom_12_1"), px, S, blend="mom_12_1")
    assert st_m["blend"] == "" and tr_m.loc[tr_m["side"] == "buy", "symbol"].unique().tolist() == ["A"]


def test_momentum_blend_uses_only_the_decision_day_values():
    # momentum flips after the decision day: the first holding is chosen from the decision day's ranks only
    oos = _oos({"A": 0.05, "B": 0.04, "C": 0.0})
    oos["mom_12_1"] = np.where(oos["date"] == DAYS[0], oos["symbol"].map({"A": -1.0, "B": 1.0, "C": 0.0}),
                               oos["symbol"].map({"A": 1.0, "B": -1.0, "C": 0.0}))
    _, tr, _ = simulate_ranked(oos, _prices(["A", "B", "C"]), replace(S, rank_every=100), blend="mom_12_1")
    assert tr.loc[tr["side"] == "buy", "symbol"].tolist() == ["B"]


def test_inverse_vol_weights_and_sector_cap():
    oos = _oos({"A": 0.05, "B": 0.04, "C": 0.03})
    oos["vol_20"] = oos["symbol"].map({"A": 0.01, "B": 0.03, "C": 0.02})
    oos["sector"] = oos["symbol"].map({"A": "X", "B": "X", "C": "UNKNOWN"})
    px = _prices(["A", "B", "C"])
    s = replace(S, rank_n=2, rank_every=100)
    _, tr, _ = simulate_ranked(oos, px, s, cost=0.0, weight="inv_vol", blend="")
    buys = tr[tr["side"] == "buy"].set_index("symbol")["value"]
    assert set(buys.index) == {"A", "B"} and buys["A"] / buys["B"] == pytest.approx(3.0)
    _, tr, _ = simulate_ranked(oos, px, s, cost=0.0, sector_cap=1, blend="")
    assert set(tr.loc[tr["side"] == "buy", "symbol"]) == {"A", "C"}  # B is a second X; UNKNOWN is not capped


def test_learned_regime_needs_past_losses_after_risk_off():
    # always below the 200-day average. Falling prices: the first risk-off window must finish before cash is chosen,
    # so the first rebalance still buys and a later one goes to cash. Rising prices: never cash.
    days = pd.bdate_range("2020-01-01", periods=120)
    syms = [f"S{i}" for i in range(4)]
    oos = pd.DataFrame([{"date": d, "symbol": sy, "fwd_mid": i * 0.01, "idx_above_ma200": 0.0}
                        for d in days for i, sy in enumerate(syms)])
    s = replace(SETTINGS, rank_n=2, capital=1000.0)
    for drift, cash_later in ((0.99, True), (1.01, False)):
        px = pd.DataFrame([{"date": d, "symbol": sy, "open": 100.0 * drift ** k, "close": 100.0 * drift ** k}
                           for k, d in enumerate(days) for sy in syms])
        _, tr, st = simulate_ranked(oos, px, s, regime="learned", blend="")
        assert tr.iloc[0]["date"] == days[1] and tr.iloc[0]["side"] == "buy"
        assert (0 < st["risk_off_rebalances"] < st["n_rebalances"]) if cash_later else st["risk_off_rebalances"] == 0


def test_coverage_filter_uses_only_dates_up_to_the_decision():
    # a universe that grows later must not make the early dates "thin": whether a date is traded may depend only on
    # how many names were scored up to that date, not on the whole period's median (that would be a look-ahead)
    days = DAYS
    syms = [f"S{i:02d}" for i in range(20)]
    px = _prices(syms)
    o = _oos({sy: 0.01 * i for i, sy in enumerate(syms)})
    o = o[(o["date"] >= days[30]) | o["symbol"].isin(syms[:4])]   # 4 names scored at first, 20 from day 30
    _, _, st = simulate_ranked(o, px, replace(S, rank_n=2))
    assert st["thin_dates_skipped"] == 0
    assert st["start"] == str(days[0].date())


def test_top_pick_with_no_next_open_is_not_swapped_using_tomorrows_bar():
    """At the decision close nobody knows that the top pick will not open tomorrow (a halt or a delisting). The
    engine used to look at tomorrow's bar and buy the next name instead: a small look-ahead that steers the book away
    from stocks about to halt. The unfilled slot must stay in cash until the next rebalance."""
    px = _prices(["A", "B"])
    px = px[~((px["symbol"] == "A") & (px["date"] == DAYS[1]))]          # A has no bar on the entry day only
    px.loc[(px["symbol"] == "B") & (px["date"] > DAYS[1]), ["open", "high", "low", "close"]] = 120.0
    eq, trades, st = simulate_ranked(_oos({"A": 0.05, "B": 0.0}), px, S, cost=0.0)
    first = trades[trades["date"] == DAYS[1]]
    assert first.empty                                                  # A cannot be bought, B was not the pick
    assert st["total_return"] == pytest.approx(0.0, abs=1e-12)           # cash missed B's rise
