"""Independent review of the live path (ledger, pretend account, autopilot state, nightly lock): each test here
failed before its fix. Research only, pretend money only."""
from __future__ import annotations

import json
import multiprocessing as mp

import pandas as pd

from ce.ledger.ledger import Ledger


# ------------------------------------------------------------------------------------------------ ledger

def test_torn_last_line_does_not_stop_the_ledger(tmp_path):
    """A crash in the middle of a write leaves an unterminated half line. Reading must not crash and the next append
    must carry on the chain (the half line was never a committed event; it is kept aside for audit)."""
    lg = Ledger(tmp_path / "l.jsonl")
    for i in range(3):
        lg.append("note", {"i": i})
    with lg.path.open("a", encoding="utf-8") as f:
        f.write('{"seq":4,"ts":"2027-01-01","kind":"no')      # torn write, no newline
    assert len(list(lg.events())) == 3
    lg.append("note", {"i": 3})
    v = lg.verify()
    assert v.ok and v.lines == 4, v
    assert [e["payload"]["i"] for e in lg.events()] == [0, 1, 2, 3]
    assert (tmp_path / "l.jsonl.torn").read_text().startswith('{"seq":4')


def test_complete_last_line_without_newline_is_kept(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    lg.append("note", {"i": 0})
    lg.append("note", {"i": 1})
    lg.path.write_bytes(lg.path.read_bytes().rstrip(b"\n"))   # crash after the line, before its newline
    lg.append("note", {"i": 2})
    v = lg.verify()
    assert v.ok and v.lines == 3, v


def _append_many(path, k, n):
    lg = Ledger(path)
    for i in range(n):
        lg.append("note", {"proc": k, "i": i})


def test_concurrent_appends_keep_one_chain(tmp_path):
    """Two runs at once (a retried cron job beside the routine) must not fork the hash chain."""
    p = tmp_path / "l.jsonl"
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_append_many, args=(p, k, 60)) for k in range(4)]
    for x in procs:
        x.start()
    for x in procs:
        x.join()
    v = Ledger(p).verify()
    assert v.ok and v.lines == 240, v


# ------------------------------------------------------------------------------------------------ autopilot state

def test_idea_recorded_during_a_daily_run_is_not_lost(tmp_path, monkeypatch):
    """`ce autopilot record-idea` while the long daily run is going: the run's save at the end must not put the idea
    counter back (a lower count would make the luck bar laxer)."""
    from ce.autopilot import run as R
    from ce.autopilot import state as S
    from ce.jobs import nightly

    live = tmp_path / "live"
    S.save(live, S.default_state("2026-12-24"))
    plan = tmp_path / "plan.md"
    plan.write_text("plan")
    before = S.load(live)["ideas_tried"]

    def daily(s, markets, update=True, crypto_watch=True):
        st = S.load(live)                              # another process records an idea meanwhile
        S.record_idea(st, plan, 2, "x", "2026-12-28")
        S.save(live, st)
        return {"markets": {}, "ledgers_ok": {}, "ok": True}

    monkeypatch.setattr(nightly, "daily", daily)
    R.daily_part(live, today="2026-12-28")
    st = S.load(live)
    assert st["ideas_tried"] == before + 2 and len(st["ideas_log"]) == 1
    assert st["last_daily"] == "2026-12-28"


def test_save_never_lowers_the_idea_counter(tmp_path):
    from ce.autopilot import state as S

    live = tmp_path / "live"
    st = S.default_state("2026-12-24")
    S.save(live, st)
    stale = S.load(live)
    fresh = S.load(live)
    plan = tmp_path / "p.md"
    plan.write_text("p")
    S.record_idea(fresh, plan, 1, today="2026-12-25")
    S.save(live, fresh)
    S.save(live, stale)                                 # an old copy saved over the new one
    assert S.load(live)["ideas_tried"] == fresh["ideas_tried"]


# ------------------------------------------------------------------------------------------------ nightly lock

def test_heavy_lock_left_by_a_crashed_run_does_not_block_forever(tmp_path):
    """A run killed by the OS (no `finally`) leaves the lock file; the next day's run must still go."""
    from dataclasses import replace

    from ce.config import SETTINGS
    from ce.jobs import nightly

    s = replace(SETTINGS, data_dir=tmp_path)
    (tmp_path / ".heavy.lock").write_text("12345")    # left behind by a killed process
    with nightly.heavy_lock(s):
        pass


def _hold_lock(data_dir, ready, release):
    from dataclasses import replace

    from ce.config import SETTINGS
    from ce.jobs import nightly

    with nightly.heavy_lock(replace(SETTINGS, data_dir=data_dir)):
        ready.set()
        release.wait(10)


def test_heavy_lock_still_stops_a_second_run_at_once(tmp_path):
    from dataclasses import replace

    import pytest

    from ce.config import SETTINGS
    from ce.jobs import nightly

    ctx = mp.get_context("fork")
    ready, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold_lock, args=(tmp_path, ready, release))
    p.start()
    try:
        assert ready.wait(10)
        with pytest.raises(RuntimeError, match="another heavy job"):
            with nightly.heavy_lock(replace(SETTINGS, data_dir=tmp_path)):
                pass
    finally:
        release.set()
        p.join()


# ------------------------------------------------------------------------------------------------ pretend account

def _bars(days, sym, px=100.0):
    return pd.DataFrame([{"symbol": sym, "date": pd.Timestamp(d), "open": px, "high": px + 0.5, "low": px - 0.5,
                          "close": px} for d in days])


def test_us_open_follows_new_york_summer_time():
    """New York opens at 13:30 UTC in summer: an order logged at 14:00 UTC must not fill at that day's open."""
    from ce.paper import account as A

    cfg = A.config_for("world_us")
    assert A.open_time("2027-07-06", cfg) == pd.Timestamp("2027-07-06 13:30")
    assert A.open_time("2027-01-05", cfg) == pd.Timestamp("2027-01-05 14:30")
    assert A.open_time("2027-07-06", A.config_for("nse_mirror")) == pd.Timestamp("2027-07-06 03:45")
    assert A.open_time("2027-07-06", A.config_for("world_crypto")) == pd.Timestamp("2027-07-06 00:00")


def test_us_summer_order_logged_after_the_open_fills_next_day(tmp_path, monkeypatch):
    from ce.paper import account as A

    lg = Ledger(tmp_path / "l.jsonl")
    days = pd.bdate_range("2027-07-05", periods=4)          # Mon 5 Jul .. Thu 8 Jul
    px = pd.concat([_bars(days, "AAA")])
    cfg = A.replace(A.config_for("world_us"), slots=1)
    sig = [{"symbol": "AAA", "rank": 1, "signal_close": 100.0, "stop": 95.0, "target": 110.0}]
    monkeypatch.setattr(A, "_now", lambda: f"{days[1].date()}T14:00:00+00:00")   # after the 13:30 UTC open
    A.run_day(lg, px[px.date <= days[0]], sig, days[0], cfg, "world_us")
    A.run_day(lg, px[px.date <= days[2]], [], days[2], cfg, "world_us")
    f = next(lg.events("paper_fill"))["payload"]
    assert f["fill_date"] == str(days[2].date())


def test_name_missing_from_a_half_updated_last_day_waits(tmp_path, monkeypatch):
    """The newest price day holds only some names (a partial update): an order for a missing name must wait for the
    next run, not be marked 'not filled' for good."""
    from ce.paper import account as A

    lg = Ledger(tmp_path / "l.jsonl")
    days = pd.bdate_range("2027-01-04", periods=4)
    full = pd.concat([_bars(days, "AAA"), _bars(days, "BBB")])
    partial = full[~((full.symbol == "BBB") & (full.date == days[1]))]
    cfg = A.PaperConfig(start_cash=10_000, slots=2, hold_days=5, open_utc="03:45")
    sig = [{"symbol": s, "rank": i + 1, "signal_close": 100.0, "stop": 95.0, "target": 110.0}
           for i, s in enumerate(("AAA", "BBB"))]
    monkeypatch.setattr(A, "_now", lambda: f"{days[0].date()}T12:00:00+00:00")
    A.run_day(lg, full[full.date <= days[0]], sig, days[0], cfg, "t")
    A.run_day(lg, partial[partial.date <= days[1]], [], days[1], cfg, "t")
    assert [e["payload"]["symbol"] for e in lg.events("paper_fill")] == ["AAA"]
    A.run_day(lg, full[full.date <= days[2]], [], days[2], cfg, "t")          # the day is complete now
    fills = {e["payload"]["symbol"]: e["payload"] for e in lg.events("paper_fill")}
    assert fills["BBB"]["status"] == "filled" and fills["BBB"]["fill_date"] == str(days[1].date())


# ------------------------------------------------------------------------------------------------ the beginner's page

def test_all_skip_day_does_not_claim_the_odds_are_good_and_explains_the_pretend_buys():
    """On an all-Skip day the page said the tool 'only speaks up when the odds are good' (its own odds check says the
    odds were no better than the usual rate) while the pretend account above it was buying 10 names."""
    from test_simple_page import _card, _market, _page, main_text

    t = main_text(_page(_market([_card("AAA", "NO TRADE", 0.3), _card("BBB", "NO TRADE", 0.31)])))
    assert "only speaks up when the odds are good" not in t
    assert "all are Skip" in t and "top 10 list" in t


# ------------------------------------------------------------------------------------------------ crypto watch

def _crypto_setup(tmp_path, monkeypatch, end):
    from dataclasses import replace

    from ce.config import SETTINGS
    from ce.data import store
    from ce.paper import run as P

    days = pd.bdate_range(end=end, periods=30)
    data = {"prices": _bars(days, "BTC")}
    monkeypatch.setattr(store, "load", lambda m: data)
    calls = []

    def fake_rank(d, s, as_of):
        calls.append(str(pd.Timestamp(as_of).date()))
        return {"decision_date": str(pd.Timestamp(as_of).date()), "top": [{"rank": 1, "symbol": "BTC", "close": 100.0}]}

    monkeypatch.setattr(P, "crypto_ranking", fake_rank)
    s = replace(SETTINGS, reports_dir=tmp_path / "live", ledger_path=tmp_path / "live" / "ledger" / "ledger.jsonl",
                model_root=tmp_path / "live" / "models")
    return P, s, data, calls


def test_crypto_watch_logs_no_list_on_stale_prices(tmp_path, monkeypatch):
    """The crypto data stopped updating: no new list may be logged for a day whose next open is long past."""
    P, s, _, calls = _crypto_setup(tmp_path, monkeypatch, "2027-01-08")
    P.crypto_watch(s, today="2027-01-25")
    assert calls == [] and not list(Ledger(s.for_market(P.CRYPTO).ledger_path).events("ranking"))
    P.crypto_watch(s, today="2027-01-09")
    assert calls == ["2027-01-08"]


def test_crypto_watch_logs_no_list_when_the_data_went_back_in_time(tmp_path, monkeypatch):
    P, s, data, calls = _crypto_setup(tmp_path, monkeypatch, "2027-01-08")
    P.crypto_watch(s, today="2027-01-09")
    data["prices"] = data["prices"][data["prices"]["date"] <= "2027-01-06"]    # a rebuild from fewer files
    P.crypto_watch(s, today="2027-01-09")
    assert calls == ["2027-01-08"]


def test_crypto_watch_does_not_run_beside_another_heavy_job(tmp_path, monkeypatch):
    """Two daily runs at once: the second must not log a second crypto list / second set of orders."""
    from dataclasses import replace

    from ce.config import SETTINGS
    from ce.jobs import nightly
    from ce.paper import run as P

    s = replace(SETTINGS, data_dir=tmp_path / "data", reports_dir=tmp_path / "live",
                ledger_path=tmp_path / "live" / "ledger" / "ledger.jsonl")
    (s.data_dir / "clean" / P.CRYPTO).mkdir(parents=True)
    (s.data_dir / "clean" / P.CRYPTO / "prices.parquet").write_text("x")
    called = []
    monkeypatch.setattr(P, "crypto_watch", lambda s, today=None: called.append(1) or {})
    monkeypatch.setattr(nightly, "write_page", lambda s, *a, **k: tmp_path / "today.html")
    ctx = mp.get_context("fork")
    ready, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold_lock, args=(s.data_dir, ready, release))
    p.start()
    try:
        assert ready.wait(10)
        out = nightly.daily(s, markets=(), update=False, crypto_watch=True)
    finally:
        release.set()
        p.join()
    assert called == [] and "another heavy job" in out["markets"][P.CRYPTO]["error"] and not out["ok"]


# ------------------------------------------------------------------------------------------------ switch rule

def test_switch_rule_compares_with_the_index_on_the_same_trades_only(tmp_path):
    """Trades whose window has no index price were left out of the index side but kept on the challenger side, so
    big wins outside the index's dates could carry a challenger that lost to the index on every comparable window."""
    import numpy as np

    from ce.autopilot import challenger as C
    from ce.autopilot import models as M
    from ce.autopilot import state as S

    mk, ch = "nse_mirror", "test_idea_v1"
    lg = Ledger(tmp_path / "l.jsonl")
    acct = M.account_name(ch, mk)
    lg.append("paper_start", {"account": acct, "start_date": "2027-01-04", "start_cash": 100000})
    days = pd.bdate_range("2027-01-04", periods=80)
    for i in range(40):            # 10 early big wins (before the index file starts), then 30 flat trades
        lg.append("paper_close", {"account": acct, "order": f"c{i}", "symbol": f"S{i}",
                                  "fill_date": str(days[i].date()), "exit_date": str(days[i + 20].date()),
                                  "ret_net": 0.05 if i < 10 else 0.0})
    for i in range(30):
        lg.append("paper_close", {"account": "tool", "order": f"t{i}", "symbol": f"T{i}",
                                  "fill_date": str(days[i].date()), "exit_date": str(days[i + 20].date()),
                                  "ret_net": -0.01})
    ix_days = pd.bdate_range(days[10], periods=120)
    index = pd.DataFrame({"date": ix_days, "close": 100 * 1.0005 ** np.arange(len(ix_days))})
    st = S.default_state("2026-12-24")
    st["models"][mk]["challenger"] = ch
    r = C.maybe_switch(lg, st, mk, index, "2027-04-01")
    assert not r["ok"] and not r.get("switched") and st["models"][mk]["challenger"] == ch


def test_sip_uses_its_own_logged_start_money_after_the_setting_changes(tmp_path, monkeypatch):
    """The user raises paper_start_cash after the accounts started: the SIP must keep buying 1/12 of the money it
    started with (it bought 1/12 of the new setting, spending money it never had)."""
    from ce.paper import account as A

    lg = Ledger(tmp_path / "l.jsonl")
    days = pd.bdate_range("2027-01-25", "2027-04-30")
    px = _bars(days, "AAA")
    ix = pd.DataFrame({"date": days, "close": [100.0 + i for i in range(len(days))]})
    sig = [{"symbol": "AAA", "rank": 1, "signal_close": 100.0, "stop": 95.0, "target": 110.0}]
    monkeypatch.setattr(A, "_now", lambda: f"{days[0].date()}T12:00:00+00:00")
    A.run_day(lg, px[px.date <= days[0]], sig, days[0], A.PaperConfig(start_cash=12_000, slots=2), "t", ix)
    bigger = A.PaperConfig(start_cash=1_200_000, slots=2)
    out = None
    for d in (days[5], days[-1]):
        out = A.run_day(lg, px[px.date <= d], [], d, bigger, "t", ix)
    buys = [e["payload"] for e in lg.events("paper_sip")]
    assert len(buys) == 4 and all(b["amount"] == 1000 for b in buys)
    assert out["sip"]["waiting_cash"] == 8000 and out["sip"]["monthly"] == 1000
