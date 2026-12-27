"""autopilot_state.json in the live folder: the once-a-week gate, the failure counter, the running count of every
idea ever tried, and per market the current model, the challenger (or null) and the models it replaced.

The file is small and rewritten whole (write to a temporary file, fsync, then rename), unlike the ledgers, which are
append-only. Every model change it records is also a ``model_change`` line in that market's ledger.

Two processes may touch it at once (the daily run, which takes long, and `ce autopilot record-idea` or
`set-challenger`). Every read-modify-write holds an OS lock on ``autopilot_state.json.lock`` (``locked`` /
``update``), the daily run writes back only the fields it owns, on top of the file as it is then, and ``save`` never
lets the idea counter go down: a stale copy saved over a newer one keeps the newer count and log.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import threading
from datetime import date
from pathlib import Path

from ce.autopilot.models import baseline_model

STATE_FILE = "autopilot_state.json"
WEEK_DAYS = 7
MAX_FAILURES = 3          # this many failed daily runs in a row: no model change until a person has looked
MARKETS = ("nse_mirror", "world_us", "world_crypto")

# How the 24 Dec 2026 count of ideas tried was made (see docs/AUTOPILOT.md, "The idea counter").
IDEAS_TRIED_2026_12_24 = 57
IDEAS_TRIED_HOW = (
    "Start from the project's own running tally of pre-declared variants run on the same years, 54 as recorded in "
    "reports/free_events_plan.md (22 Dec 2026). That tally counts every variant in README.md and reports/*_plan.md up "
    "to then, each market a variant ran on as its own trial where the plan counted it so (about 14 early versions; "
    "sig_portfolio 6; sig_features 2; sig_ensemble 2; sig_targets 2; leads 2; factors 6 variants x 2 markets = 12 with "
    "28 earlier = 40; fip 1; monthly rank model and momentum, Brazil re-run, top 20 and top 30 = about 52; free "
    "results-date features 2 = 54). Added since: SEC fundamentals model (sec_fund_plan.md) 1; monthly rank model on "
    "crypto and on FX (crypto_fx_plan.md) 2. Not counted: the offline news layer (closed before any run, no data), the "
    "one-time locked-year test (it re-tested frozen models, no new idea; the year is spent), the SIP plan and the "
    "pretend account (no selection idea), placebo and survivorship checks. Baselines (12-1 momentum, the basket) are "
    "comparisons, not ideas. Total 57. When in doubt the count is rounded up, never down: a higher count only makes "
    "the bar stricter.")


def default_state(today: str | None = None, models: dict | None = None) -> dict:
    return {
        "schema": 1,
        "note": "Pretend money only. No broker, no real orders. See docs/AUTOPILOT.md.",
        "last_improvement": today or str(date.today()),
        "ideas_tried": IDEAS_TRIED_2026_12_24,
        "ideas_tried_how": IDEAS_TRIED_HOW,
        "ideas_log": [],
        "failures": 0,
        "failures_total": 0,
        "last_failure": None,
        "last_daily": None,
        "models": models or {m: {"current": baseline_model(m), "challenger": None, "previous": []} for m in MARKETS},
    }


def state_path(live_dir: Path) -> Path:
    return Path(live_dir) / STATE_FILE


def load(live_dir: Path, create: bool = False) -> dict:
    p = state_path(live_dir)
    if not p.exists():
        if not create:
            raise FileNotFoundError(f"{p} not found (create it with `ce autopilot init --live-dir ...`)")
        return default_state()
    st = json.loads(p.read_text(encoding="utf-8"))
    for m in MARKETS:
        st.setdefault("models", {}).setdefault(m, {"current": baseline_model(m), "challenger": None, "previous": []})
    return st


_held = threading.local()


@contextlib.contextmanager
def locked(live_dir: Path):
    """Exclusive OS lock for a read-modify-write of the state file (re-entrant within one thread; freed if the
    process dies)."""
    if getattr(_held, "depth", 0):
        _held.depth += 1
        try:
            yield
        finally:
            _held.depth -= 1
        return
    p = state_path(live_dir).with_name(STATE_FILE + ".lock")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        _held.depth = 1
        try:
            yield
        finally:
            _held.depth = 0
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def save(live_dir: Path, st: dict) -> Path:
    p = state_path(live_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with locked(live_dir):
        if p.exists():
            try:
                disk = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                disk = {}
            if int(disk.get("ideas_tried", 0)) > int(st.get("ideas_tried", 0)):   # the count never goes down
                st["ideas_tried"] = int(disk["ideas_tried"])
                st["ideas_log"] = disk.get("ideas_log", st.get("ideas_log", []))
        tmp = p.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(st, indent=1, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    return p


def update(live_dir: Path, fn, create: bool = True) -> dict:
    """Load, apply ``fn(state)`` and save, all under the lock. Returns the saved state."""
    with locked(live_dir):
        st = load(live_dir, create=create)
        fn(st)
        save(live_dir, st)
    return st


def improvement_due(st: dict, today: str | date) -> bool:
    """The weekly part runs at most once a week: due when ``last_improvement`` is unset or 7+ days before today."""
    last = st.get("last_improvement")
    if not last:
        return True
    t = today if isinstance(today, date) else date.fromisoformat(str(today)[:10])
    return (t - date.fromisoformat(str(last)[:10])).days >= WEEK_DAYS


def record_idea(st: dict, plan: str | Path, variants: int = 1, note: str = "", today: str | None = None,
                root: Path | None = None) -> dict:
    """Count a new idea BEFORE its test runs. Its plan file must exist (written first); each pre-declared variant
    counts once. The count never goes down."""
    pp = Path(plan)
    if root is not None and not pp.is_absolute():
        pp = root / pp
    if not pp.exists():
        raise FileNotFoundError(f"plan {plan} not found: write the plan before the run")
    if int(variants) < 1:
        raise ValueError("variants must be 1 or more")
    st["ideas_tried"] = int(st.get("ideas_tried", 0)) + int(variants)
    st.setdefault("ideas_log", []).append({"date": today or str(date.today()), "plan": str(plan),
                                           "variants": int(variants), "note": note,
                                           "ideas_tried_after": st["ideas_tried"]})
    return st
