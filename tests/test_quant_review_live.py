"""Live resolution must follow the backtest labels (round-3 quant review).

1. With circuit locks an exit that falls on a locked last day of the window waits for the next unlocked open, as in
   the labels. Before the fix the live window was cut at the horizon, so such a trade never resolved and silently
   dropped out of the live track record.
2. Live resolution called a stopped stock ended one market day earlier than the backtest labels do.
"""
from dataclasses import replace

import pandas as pd

from ce.config import SETTINGS
from ce.labels.triple_barrier import label_panel
from ce.learning import loop
from ce.ledger.ledger import Ledger

DAYS = pd.bdate_range("2024-01-01", periods=100)
H = 5


def _bars(sym, days, price, rng=0.01):
    return pd.DataFrame({"date": days, "symbol": sym, "open": price, "high": price * (1 + rng),
                         "low": price * (1 - rng), "close": price})


def _feats(prices, atr=0.1):
    return prices[["symbol", "date"]].assign(atr=atr)


def _card(sym, d):
    return {"symbol": sym, "decision_date": str(d.date()), "level": "HIGH", "atr": 1.0, "odds": 0.5, "odds_raw": 0.5,
            "checks_agree": 0, "checks_active": 4, "votes": {}, "entry_zone": [0, 1e9]}


def test_live_resolve_waits_past_a_locked_last_day(tmp_path):
    s = replace(SETTINGS, horizon=H, label_lock_aware=True)
    d = DAYS[10]
    p = _bars("LK", DAYS[:40], 100.0, rng=0.001)     # range 0.2 < 1 ATR: no barrier hit, time exit
    last = DAYS[10 + H]
    m = p["date"] == last                            # the time-exit day is circuit-locked (no range)
    p.loc[m, ["open", "high", "low", "close"]] = 101.0
    p.loc[p["date"] == DAYS[10 + H + 1], "open"] = 100.5
    lg = Ledger(tmp_path / "l.jsonl")
    lg.record_prediction(_card("LK", d))
    assert loop.resolve(lg, p, s) == 1
    o = next(lg.events("outcome"))["payload"]
    assert o["exit_date"] == str(DAYS[10 + H + 1].date())


def test_live_resolve_calls_a_stock_ended_on_the_same_day_as_the_labels(tmp_path):
    s = replace(SETTINGS, horizon=H)
    d = DAYS[30]
    stop = 32                                         # last bar DAYS[32]
    halt = _bars("HALT", DAYS[: stop + 1], 100.0)
    alive = _bars("ALIVE", DAYS, 50.0)
    lg = Ledger(tmp_path / "l.jsonl")
    lg.record_prediction(_card("HALT", d))
    upto = lambda k: pd.concat([halt, alive[alive["date"] <= DAYS[k]]], ignore_index=True)  # noqa: E731
    # the labels call HALT ended only once the market has traded H + 1 days past its last bar
    lab = label_panel(upto(stop + H), _feats(upto(stop + H)), H, 2.0, 1.0, 0.004)
    assert lab.loc[(lab["symbol"] == "HALT") & (lab["date"] == d), "label"].isna().all()
    assert loop.resolve(lg, upto(stop + H), s) == 0
    assert loop.resolve(lg, upto(stop + H + 1), s) == 1
