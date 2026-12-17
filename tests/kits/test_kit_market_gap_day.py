"""Kit: the whole market opens 10% lower (a circuit-breaker day). Trades entered that morning are bought at the real
gap-down open, with barriers measured from it; open trades whose stop sits above that open are stopped AT THE OPEN
(a gap through the stop), never at the stop price; the paper portfolio sizes and fills at the real prices."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from ce.backtest.portfolio import simulate
from ce.features.technical import atr
from ce.labels.triple_barrier import label_panel
from kits.scenarios import KIT_SETTINGS, clean, flat_bars, inject_crash, market_dates, raw_market

S = KIT_SETTINGS
COST = S.cost_round_trip
N, G = 70, 40                      # day G opens at 90 for every stock (it closed at 100 the day before)
SYMS = ("A", "B", "C")


def _toy():
    frames = []
    for s in SYMS:
        b = flat_bars(N, symbol=s)
        after = np.arange(N) >= G
        b.loc[after, ["open", "close"]] = 90.0
        b.loc[after, "high"], b.loc[after, "low"] = 90.5, 89.5
        frames.append(b)
    p = pd.concat(frames, ignore_index=True)
    p["traded_value"] = p["close"] * p["volume"]
    return p


@pytest.fixture(scope="module")
def toy():
    p = _toy()
    feats = pd.concat([pd.DataFrame({"symbol": g["symbol"], "date": g["date"], "atr": atr(g, S.atr_window)})
                       for _, g in p.groupby("symbol")], ignore_index=True)
    lab = label_panel(p, feats, S.horizon, S.target_atr, S.stop_atr, COST)
    return p, lab, pd.DatetimeIndex(sorted(p["date"].unique()))


def _row(lab, s, d):
    return lab[(lab["symbol"] == s) & (lab["date"] == d)].iloc[0]


def test_entry_on_the_gap_day_uses_the_real_open(toy):
    _, lab, d = toy
    r = _row(lab, "C", d[G - 1])
    assert r["entry"] == 90.0 and r["entry_date"] == d[G]
    assert r["exit"] == 90.0 and r["hold_days"] == S.horizon and r["label"] == 0   # stop is 89, never touched
    assert r["ret_net"] == pytest.approx(-COST)


def test_open_trade_gapping_through_its_stop_exits_at_the_open(toy):
    _, lab, d = toy
    r = _row(lab, "A", d[G - 5])
    assert r["entry"] == 100.0
    assert r["exit"] == 90.0 and r["exit_date"] == d[G] and r["hold_days"] == 5   # not the 99 stop
    assert r["ret_net"] == pytest.approx(90 * (1 - COST / 2) / 100 - 1 - COST / 2)
    assert r["r_mult"] == pytest.approx((90 * (1 - COST / 2) - 100 * (1 + COST / 2)) / 1.0)


def test_paper_portfolio_fills_and_sizes_at_the_real_prices(toy):
    p, lab, d = toy
    rows = [_row(lab, "A", d[G - 5]), _row(lab, "B", d[G - 5]), _row(lab, "C", d[G - 1])]
    sig = pd.DataFrame([{"symbol": r["symbol"], "date": r["date"], "level": "HIGH", "prob": 0.7,
                         "entry_date": r["entry_date"], "exit_date": r["exit_date"], "entry": r["entry"],
                         "exit": r["exit"], "atr": 1.0, "sector": r["symbol"], "vix_pct": 0.5, "label": r["label"]}
                        for r in rows])
    closes = p.pivot_table(index="date", columns="symbol", values="close").sort_index().ffill()
    eq, tr = simulate(sig, closes, S, prices=p)
    tr = tr.set_index("symbol")
    h = COST / 2
    for s in ("A", "B"):
        sh = tr.at[s, "shares"]
        assert tr.at[s, "exit"] == 90.0
        assert tr.at[s, "pnl"] == pytest.approx(sh * (90 * (1 - h) - 100 * (1 + h)))
    # C is bought at the 90 open, sized from the equity marked at the previous close (A and B still at 100) and
    # with the cash held before A and B are sold that day
    e_prev = eq.loc[d[G - 1], "equity"]
    cash = S.capital - (tr.at["A", "shares"] + tr.at["B", "shares"]) * 100 * (1 + h)
    want = np.floor(min(S.risk_per_trade * e_prev / (S.stop_atr * 1.0), 0.20 * e_prev / 90, cash / (90 * (1 + h))))
    assert tr.at["C", "entry"] == 90.0 and tr.at["C", "shares"] == want


@pytest.fixture(scope="module")
def market():
    m = clean(raw_market())
    d = market_dates(m)
    gday = d[500]
    m = inject_crash(m, gday, days=1, total=0.10, gap_share=1.0)
    return m, gday, build_panel(m, S)


def test_market_gap_day_entries_and_gap_stops_use_the_open(market):
    m, gday, P = market
    opens = m["prices"].loc[m["prices"]["date"] == gday].set_index("symbol")["open"]
    ent = P[P["entry_date"] == gday]
    assert len(ent) >= 20
    assert np.allclose(ent["entry"].to_numpy(), opens.reindex(ent["symbol"]).to_numpy())
    live = P[(P["entry_date"] < gday) & (P["exit_date"] >= gday) & P["atr"].gt(0)].copy()
    live["stop"] = live["entry"] - S.stop_atr * live["atr"]
    live["o"] = opens.reindex(live["symbol"]).to_numpy()
    through = live[live["o"] <= live["stop"]]
    assert len(through) >= 50
    assert (through["exit_date"] == gday).all()
    assert np.allclose(through["exit"], through["o"])
    assert (through["exit"] < through["stop"]).all()                  # loss bigger than the stop promised
