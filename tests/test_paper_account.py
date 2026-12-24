"""Pretend account (ce.paper.account): no double trading, orders logged before results, exits, costs, SIP maths,
and no broker code anywhere. Research only."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from ce.ledger.ledger import Ledger
from ce.paper import account as A

SRC = Path(__file__).resolve().parents[1] / "src" / "ce"


def _prices(days, rows):
    """rows: {symbol: [(open, high, low, close), ...]} aligned with ``days``."""
    out = []
    for sy, bars in rows.items():
        for d, (o, h, lo, c) in zip(days, bars):
            out.append({"symbol": sy, "date": pd.Timestamp(d), "open": o, "high": h, "low": lo, "close": c})
    return pd.DataFrame(out)


DAYS = pd.bdate_range("2027-01-04", periods=30)
CFG = A.PaperConfig(start_cash=10_000, slots=2, hold_days=5, cost_round_trip=0.003, open_utc="03:45")


def _flat(n=30, px=100.0):
    return [(px, px + 0.5, px - 0.5, px)] * n


def _order_ts(ledger, symbol):
    return [e for e in ledger.events("paper_order") if e["payload"]["symbol"] == symbol][0]


def _run(ledger, prices, day, signals, monkeypatch, now):
    monkeypatch.setattr(A, "_now", lambda: now)
    return A.run_day(ledger, prices, signals, day, CFG, "test")


def _sig(sy, stop=95.0, target=110.0):
    return {"symbol": sy, "rank": 1, "signal_close": 100.0, "stop": stop, "target": target, "levels_from": "card"}


def test_no_double_trading_same_day(tmp_path, monkeypatch):
    lg = Ledger(tmp_path / "l.jsonl")
    px = _prices(DAYS, {"AAA": _flat(), "BBB": _flat()})
    d0 = DAYS[0]
    now = f"{d0.date()}T12:00:00+00:00"
    _run(lg, px[px.date <= d0], d0, [_sig("AAA"), _sig("BBB")], monkeypatch, now)
    _run(lg, px[px.date <= d0], d0, [_sig("AAA"), _sig("BBB")], monkeypatch, now)
    assert len(list(lg.events("paper_order"))) == 2
    assert len(list(lg.events("paper_start"))) == 1
    # next day twice: one fill per order, still no new orders for names already held
    d1 = DAYS[1]
    for _ in range(2):
        _run(lg, px[px.date <= d1], d1, [_sig("AAA"), _sig("BBB")], monkeypatch, f"{d1.date()}T12:00:00+00:00")
    assert len(list(lg.events("paper_fill"))) == 2
    assert len(list(lg.events("paper_order"))) == 2
    assert lg.verify().ok


def test_orders_logged_before_the_fill_open(tmp_path, monkeypatch):
    lg = Ledger(tmp_path / "l.jsonl")
    px = _prices(DAYS, {"AAA": _flat()})
    d0 = DAYS[0]
    # logged after the next session's open had already passed: must not fill at that open
    late = f"{DAYS[1].date()}T09:00:00+00:00"
    _run(lg, px[px.date <= d0], d0, [_sig("AAA")], monkeypatch, late)
    _run(lg, px[px.date <= DAYS[2]], DAYS[2], [], monkeypatch, late)
    f = next(lg.events("paper_fill"))["payload"]
    assert f["fill_date"] == str(DAYS[2].date())
    o = _order_ts(lg, "AAA")
    assert pd.Timestamp(o["ts"]).tz_convert(None) < A.open_time(f["fill_date"], CFG)
    assert o["payload"]["result_known"] is False and len(o["hash"]) == 64


def test_refuses_orders_when_later_prices_are_known(tmp_path, monkeypatch):
    lg = Ledger(tmp_path / "l.jsonl")
    px = _prices(DAYS, {"AAA": _flat()})
    with pytest.raises(ValueError, match="look-ahead"):
        _run(lg, px, DAYS[0], [_sig("AAA")], monkeypatch, f"{DAYS[0].date()}T12:00:00+00:00")
    assert not list(lg.events("paper_order"))


def _one_trade(tmp_path, monkeypatch, bars, stop=95.0, target=110.0, upto=12):
    lg = Ledger(tmp_path / "l.jsonl")
    px = _prices(DAYS, {"AAA": bars})
    _run(lg, px[px.date <= DAYS[0]], DAYS[0], [_sig("AAA", stop, target)], monkeypatch,
         f"{DAYS[0].date()}T12:00:00+00:00")
    for d in DAYS[1:upto]:
        _run(lg, px[px.date <= d], d, [], monkeypatch, f"{d.date()}T12:00:00+00:00")
    return lg


def test_exit_at_stop(tmp_path, monkeypatch):
    bars = _flat()
    bars[3] = (99.0, 99.5, 94.0, 96.0)                  # touches the stop on day 3
    lg = _one_trade(tmp_path, monkeypatch, bars)
    c = next(lg.events("paper_close"))["payload"]
    assert c["reason"] == "stop" and c["exit_date"] == str(DAYS[3].date()) and c["exit_price"] == 95.0


def test_exit_at_target_and_gap(tmp_path, monkeypatch):
    bars = _flat()
    bars[2] = (112.0, 113.0, 111.0, 112.0)              # gaps above the target: out at that open
    lg = _one_trade(tmp_path, monkeypatch, bars)
    c = next(lg.events("paper_close"))["payload"]
    assert c["reason"] == "target" and c["exit_price"] == 112.0


def test_both_levels_one_day_assumes_stop(tmp_path, monkeypatch):
    bars = _flat()
    bars[2] = (100.0, 111.0, 94.0, 100.0)
    lg = _one_trade(tmp_path, monkeypatch, bars)
    assert next(lg.events("paper_close"))["payload"]["reason"] == "stop"


def test_time_exit_and_costs(tmp_path, monkeypatch):
    bars = _flat()
    lg = _one_trade(tmp_path, monkeypatch, bars)
    f = next(lg.events("paper_fill"))["payload"]
    c = next(lg.events("paper_close"))["payload"]
    assert c["reason"] == "time" and c["sessions_held"] == CFG.hold_days
    assert c["exit_date"] == str(DAYS[1 + CFG.hold_days].date())
    assert f["price"] == pytest.approx(100.0 * 1.0015)
    assert c["ret_net"] == pytest.approx(0.9985 / 1.0015 - 1)        # flat price: the loss is the 0.3% cost
    assert f["shares"] == int(f["shares"])                             # whole shares
    st = A.state(lg)
    assert st["cash"] == pytest.approx(10_000 - f["cost"] + c["proceeds"])


def test_crypto_costs_and_fractional_units():
    c = A.config_for("world_crypto")
    assert c.cost_round_trip == 0.004 and c.watch_only and not c.whole_shares and c.slots == 5
    assert A.config_for("nse_mirror").cost_round_trip == 0.003


def test_no_fill_when_open_below_stop(tmp_path, monkeypatch):
    bars = _flat()
    bars[1] = (94.0, 95.0, 93.0, 94.0)
    lg = _one_trade(tmp_path, monkeypatch, bars, upto=3)
    f = next(lg.events("paper_fill"))["payload"]
    assert f["status"] == "not_filled" and not list(lg.events("paper_close"))


def test_max_loss_caps_the_size(tmp_path, monkeypatch):
    lg = Ledger(tmp_path / "l.jsonl")
    cfg = A.PaperConfig(start_cash=10_000, slots=2, hold_days=5, max_loss_text="50")
    px = _prices(DAYS, {"AAA": _flat()})
    monkeypatch.setattr(A, "_now", lambda: f"{DAYS[0].date()}T12:00:00+00:00")
    A.run_day(lg, px[px.date <= DAYS[0]], [_sig("AAA")], DAYS[0], cfg, "test")
    monkeypatch.setattr(A, "_now", lambda: f"{DAYS[1].date()}T12:00:00+00:00")
    A.run_day(lg, px[px.date <= DAYS[1]], [], DAYS[1], cfg, "test")
    f = next(lg.events("paper_fill"))["payload"]
    per = f["price"] - 95.0 * (1 - 0.0015)
    assert f["shares"] * per <= 50 + 1e-9 and f["shares"] < 50      # equal weight alone would buy ~49.9 shares


def test_sip_account_math(tmp_path, monkeypatch):
    lg = Ledger(tmp_path / "l.jsonl")
    days = pd.bdate_range("2027-01-25", "2027-04-30")
    px = _prices(days, {"AAA": _flat(len(days))})
    ix = pd.DataFrame({"date": days, "close": [100.0 + i for i in range(len(days))]})
    cfg = A.PaperConfig(start_cash=12_000, slots=2, sip_months=12)
    monkeypatch.setattr(A, "_now", lambda: f"{days[0].date()}T12:00:00+00:00")
    assert not A.run_day(lg, px[px.date <= days[0]], [], days[0], cfg, "test", ix)["started"]  # no list, no start
    A.run_day(lg, px[px.date <= days[0]], [_sig("AAA")], days[0], cfg, "test", ix)
    out = None
    for d in (days[5], days[-1], days[-1]):           # the last day twice: no second buy
        out = A.run_day(lg, px[px.date <= d], [], d, cfg, "test", ix)
    buys = [e["payload"] for e in lg.events("paper_sip")]
    # first session after the start, then the first session of Feb, Mar, Apr
    assert [b["month"] for b in buys] == ["2027-01", "2027-02", "2027-03", "2027-04"]
    assert buys[0]["date"] == str(days[1].date())
    assert all(b["amount"] == 1000 for b in buys)
    last = float(ix["close"].iloc[-1])
    units = sum(1000 * 0.999 / b["index_close"] for b in buys)
    assert out["sip"]["value"] == pytest.approx(units * last + 8000)
    assert out["index"]["value"] == pytest.approx(12_000 * 0.999 * last / float(ix["close"].iloc[0]))
    assert out["verdict"] == A.TOO_EARLY and out["too_early"]


def test_signals_use_card_levels_else_atr():
    ranked = {"decision_date": "2027-01-04", "top": [{"rank": 1, "symbol": "AAA", "close": 100.0},
                                                     {"rank": 2, "symbol": "BBB", "close": 50.0}]}
    cards = [{"symbol": "AAA", "decision_date": "2027-01-04", "stop": 97.0, "target": 106.0}]
    s = A.signals_from_ranked(ranked, cards, {"BBB": 2.0}, CFG)
    assert (s[0]["stop"], s[0]["target"], s[0]["levels_from"]) == (97.0, 106.0, "card")
    assert (s[1]["stop"], s[1]["target"], s[1]["levels_from"]) == (48.0, 54.0, "atr")


BROKER_WORDS = ("kite", "zerodha", "alpaca", "ccxt", "ib_insync", "binance.client", "place_order", "smartapi",
                "upstox", "dhan", "fyers", "api.binance.com", "order/test", "/api/v3/order")


def test_no_broker_or_exchange_order_code():
    """Nothing in the code base can send an order anywhere: no broker or exchange trading library or endpoint, and
    the paper package makes no network calls at all."""
    for f in SRC.rglob("*.py"):
        low = f.read_text(encoding="utf-8").lower()
        for w in BROKER_WORDS:
            assert w not in low, f"{w} in {f}"
    for f in (SRC / "paper").rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
        mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not mods & {"requests", "urllib", "http", "socket", "aiohttp", "httpx", "websocket", "websockets"}, f


def test_page_shows_accounts_and_too_early(tmp_path, monkeypatch):
    from ce.app import simple_page

    lg = Ledger(tmp_path / "l.jsonl")
    px = _prices(DAYS, {"AAA": _flat()})
    ix = pd.DataFrame({"date": DAYS, "close": 100.0})
    monkeypatch.setattr(A, "_now", lambda: f"{DAYS[0].date()}T12:00:00+00:00")
    A.run_day(lg, px[px.date <= DAYS[0]], [_sig("AAA")], DAYS[0], CFG, "test", ix)
    acc = A.run_day(lg, px[px.date <= DAYS[3]], [], DAYS[3], CFG, "test", ix)
    m = simple_page.payload([], None, str(DAYS[3].date()))
    m.update({"key": "nse_mirror", "name": "India (NSE)", "currency": "₹", "locale": "en-IN", "bench": "Nifty 50",
              "paper_account": json.loads(json.dumps(acc, default=str))})
    w = {"key": "world_crypto", "ranked": {"decision_date": "2027-01-07", "top": [{"rank": 1, "symbol": "BTC", "close": 1.0}]},
         "paper_account": json.loads(json.dumps(acc, default=str)) | {"watch_only": True}}
    html = simple_page.render(simple_page.page([m], built=str(DAYS[3].date()), watch=w))
    for s in ("Tool&#x27;s paper account", "Index SIP", "held from the start", "Too early to judge",
              "Crypto (watch only)", "Watch only", "Research only"):
        assert s in html, s
    assert not simple_page.BANNED.search(html)
