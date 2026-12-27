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
