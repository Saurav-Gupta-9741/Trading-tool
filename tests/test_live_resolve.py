"""Live resolution of predictions: a stock that stops trading must still get an outcome (closed at its last price, as
the backtest labels do once the market has traded a full horizon past its last bar), otherwise failed stocks drop out
of the live track record and the hit rate looks better than it is."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ce.config import SETTINGS
from ce.learning import loop
from ce.ledger.ledger import Ledger

DAYS = pd.bdate_range("2024-01-01", periods=80)


def _bars(sym, days, price):
    return pd.DataFrame({"date": days, "symbol": sym, "open": price, "high": price * 1.001, "low": price * 0.999,
                         "close": price})


def _card(sym, d):
    return {"symbol": sym, "decision_date": str(d.date()), "level": "HIGH", "atr": 1.0, "odds": 0.5, "odds_raw": 0.5,
            "checks_agree": 0, "checks_active": 4, "votes": {}}


def test_stopped_stock_resolves_at_its_last_price(tmp_path):
    s = replace(SETTINGS, horizon=20)
    d = DAYS[10]
    # DEAD trades 5 more days after the decision, falling, then stops; the market goes on for 64 more days
    dead = _bars("DEAD", DAYS[:16], 100.0)
    dead.loc[dead["date"] > d, ["open", "high", "low", "close"]] = 99.5
    alive = _bars("ALIVE", DAYS, 50.0)
    prices = pd.concat([dead, alive], ignore_index=True)
    lg = Ledger(tmp_path / "l.jsonl")
    h = lg.record_prediction(_card("DEAD", d))
    assert loop.resolve(lg, prices, s) == 1
    out = [e["payload"] for e in lg.events("outcome") if e["payload"]["prediction"] == h][0]
    assert out["exit_date"] == str(DAYS[15].date()) and out["label"] == 0
    assert np.isfinite(out["r_mult"]) and out["r_mult"] < 0


def test_recently_stopped_stock_waits(tmp_path):
    # the market has not yet traded a full horizon past the stock's last bar: it may only be a short halt, so wait
    s = replace(SETTINGS, horizon=20)
    d = DAYS[60]
    prices = pd.concat([_bars("HALT", DAYS[:70], 100.0), _bars("ALIVE", DAYS, 50.0)], ignore_index=True)
    lg = Ledger(tmp_path / "l.jsonl")
    lg.record_prediction(_card("HALT", d))
    assert loop.resolve(lg, prices, s) == 0
