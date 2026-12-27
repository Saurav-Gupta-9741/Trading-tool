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
