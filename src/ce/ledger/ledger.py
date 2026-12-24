"""Append-only, hash-chained prediction ledger (plan rule 5).

Every line is one JSON event: {seq, ts, kind, payload, prev, hash}. ``hash`` = sha256 of the canonical JSON of the
other fields, and ``prev`` is the previous line's hash, so editing, deleting or reordering any past line breaks the
chain and ``verify()`` reports the first bad line. Nothing in this module can rewrite a line: the file is only ever
opened in append mode. Outcomes and post-mortems are new events that point at a prediction id.

Event kinds: prediction, outcome, model_change, postmortem, final_check, note, ranking (the day's ranked top-n list)
and ranking_outcome (its result once the holding window has passed); paper_start, paper_order, paper_fill, paper_close
and paper_sip are the pretend account's lines (ce.paper.account; no broker, no real orders). model_ranking is the day's
list of a model other than the market's original one (a challenger, or a model that replaced the original), tagged
with its model_id (ce.autopilot); its pretend account's lines carry account "model:<id>".
"""
from __future__ import annotations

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

    def _tail(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, GENESIS
        last = None
        with self.path.open("rb") as f:
            try:
                f.seek(-65536, os.SEEK_END)
            except OSError:
                f.seek(0)
            for line in f.read().splitlines():
                if line.strip():
                    last = line
        e = json.loads(last)
        return int(e["seq"]), e["hash"]

    def append(self, kind: str, payload: dict, ts: str | None = None) -> dict:
        if kind not in KINDS:
            raise LedgerError(f"unknown kind {kind}")
        seq, prev = self._tail()
        body = {"seq": seq + 1, "ts": ts or datetime.now(timezone.utc).isoformat(), "kind": kind,
                "payload": payload, "prev": prev}
        body["hash"] = _digest(body)
        with self.path.open("a", encoding="utf-8") as f:  # append-only
            f.write(_canon(body) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return body

    def events(self, kind: str | None = None):
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    if kind is None or e["kind"] == kind:
                        yield e

    def verify(self) -> VerifyResult:
        prev, n = GENESIS, 0
        if not self.path.exists():
            return VerifyResult(True, 0)
        with self.path.open(encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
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
