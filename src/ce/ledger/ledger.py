"""Append-only, hash-chained prediction ledger (plan rule 5).

Every line is one JSON event: {seq, ts, kind, payload, prev, hash}. ``hash`` = sha256 of the canonical JSON of the
other fields, and ``prev`` is the previous line's hash, so editing, deleting or reordering any past line breaks the
chain and ``verify()`` reports the first bad line. Nothing in this module can rewrite a committed line: events are
only ever appended (the one exception is moving aside a torn, never-committed half line, see below). Outcomes and
post-mortems are new events that point at a prediction id.

Crash and concurrency safety: every append holds an exclusive lock on ``<ledger>.lock`` (an OS lock, released when
the process dies, so a crash never leaves it stuck) while it reads the tail and writes, so two runs at once cannot
fork the chain. A write cut off by a crash leaves an unterminated last line; it was never a committed event (append
had not returned), so readers skip it and the next append moves it to ``<ledger>.torn`` (kept for audit) before
writing. A complete last line that only lost its newline is kept.

Event kinds: prediction, outcome, model_change, postmortem, final_check, note, ranking (the day's ranked top-n list)
and ranking_outcome (its result once the holding window has passed); paper_start, paper_order, paper_fill, paper_close
and paper_sip are the pretend account's lines (ce.paper.account; no broker, no real orders). model_ranking is the day's
list of a model other than the market's original one (a challenger, or a model that replaced the original), tagged
with its model_id (ce.autopilot); its pretend account's lines carry account "model:<id>".
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64
KINDS = {"prediction", "outcome", "model_change", "postmortem", "final_check", "note", "ranking", "ranking_outcome",
         # the pretend account (ce.paper.account): no broker, no real orders
         "paper_start", "paper_order", "paper_fill", "paper_close", "paper_sip",
         # a challenger's (or a replacement model's) daily list, tagged with its model_id (ce.autopilot)
         "model_ranking"}


def _canon(d: dict) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)


def _digest(d: dict) -> str:
    return hashlib.sha256(_canon(d).encode()).hexdigest()


class LedgerError(RuntimeError):
    pass


@dataclass
class VerifyResult:
    ok: bool
    lines: int
    bad_line: int | None = None
    reason: str = ""


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _locked(self):
        with open(self.path.with_name(self.path.name + ".lock"), "a") as lk:
            fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lk.fileno(), fcntl.LOCK_UN)

    def _repair_tail(self) -> None:
        """Under the lock: finish a last line that only lost its newline, or move a torn half line aside."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with self.path.open("rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) == b"\n":
                return
            size = f.seek(0, os.SEEK_END)
            start = max(0, size - (1 << 20))
            f.seek(start)
            chunk = f.read()
            cut = chunk.rfind(b"\n")
            if cut < 0 and start > 0:
                raise LedgerError(f"{self.path}: last line longer than 1 MiB and unterminated")
            line_start = start + cut + 1
            tail = chunk[cut + 1:]
            try:
                json.loads(tail)
                complete = True
            except (json.JSONDecodeError, UnicodeDecodeError):
                complete = False
            if complete:
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
            else:
                with open(self.path.with_name(self.path.name + ".torn"), "ab") as t:
                    t.write(tail + b"\n")
                    t.flush()
                    os.fsync(t.fileno())
                f.truncate(line_start)
            f.flush()
            os.fsync(f.fileno())

    def _tail(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, GENESIS
        last = None
        with self.path.open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            n = 65536
            while True:
                f.seek(max(0, size - n))
                lines = f.read().splitlines()
                if size - n > 0:
                    lines = lines[1:]           # the first piece may be part of a longer line
                full = [x for x in lines if x.strip()]
                if full or size - n <= 0:
                    break
                n *= 4
            last = full[-1] if full else None
        if last is None:
            return 0, GENESIS
        e = json.loads(last)
        return int(e["seq"]), e["hash"]

    def append(self, kind: str, payload: dict, ts: str | None = None) -> dict:
        if kind not in KINDS:
            raise LedgerError(f"unknown kind {kind}")
        with self._locked():
            self._repair_tail()
            seq, prev = self._tail()
            body = {"seq": seq + 1, "ts": ts or datetime.now(timezone.utc).isoformat(), "kind": kind,
                    "payload": payload, "prev": prev}
            body["hash"] = _digest(body)
            with self.path.open("a", encoding="utf-8") as f:  # append-only
                f.write(_canon(body) + "\n")
                f.flush()
                os.fsync(f.fileno())
        return body

    def _lines(self):
        """(line number, text) of every non-empty line, without an unterminated torn last line."""
        with self.path.open(encoding="utf-8", errors="replace") as f:
            prev = None
            for i, line in enumerate(f, start=1):
                if prev is not None:
                    yield prev
                prev = (i, line)
            if prev is not None:
                i, line = prev
                if line.endswith("\n"):
                    yield prev
                else:
                    try:
                        json.loads(line)
                        yield prev
                    except json.JSONDecodeError:
                        pass                    # a write cut off by a crash: not a committed event

    def events(self, kind: str | None = None):
        if not self.path.exists():
            return
        for _, line in self._lines():
            if line.strip():
                e = json.loads(line)
                if kind is None or e["kind"] == kind:
                    yield e

    def verify(self) -> VerifyResult:
        prev, n = GENESIS, 0
        if not self.path.exists():
            return VerifyResult(True, 0)
        for i, line in self._lines():
            if not line.strip():
                continue
            n += 1
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                return VerifyResult(False, n, i, "not valid JSON")
            h = e.pop("hash", None)
            if e.get("seq") != n:
                return VerifyResult(False, n, i, "sequence broken (line removed or reordered)")
            if e.get("prev") != prev:
                return VerifyResult(False, n, i, "chain broken (previous line changed)")
            if _digest(e) != h:
                return VerifyResult(False, n, i, "content changed after it was written")
            prev = h
        return VerifyResult(True, n)

    # convenience
    def record_prediction(self, card: dict, ts: str | None = None) -> str:
        e = self.append("prediction", card, ts)
        return e["hash"]

    def record_outcome(self, prediction_hash: str, outcome: dict, ts: str | None = None) -> dict:
        return self.append("outcome", {"prediction": prediction_hash, **outcome}, ts)

    def open_predictions(self) -> list[dict]:
        done = {e["payload"]["prediction"] for e in self.events("outcome")}
        return [e for e in self.events("prediction") if e["hash"] not in done]
