"""`ce autopilot`: the daily part every run, the weekly part at most once a week (gated by autopilot_state.json).

Daily part
  1. ``ce daily`` against the live folder: refresh data when mirrors are set, run India and the US, the crypto
     watch, rebuild today.html, verify every ledger (the stale-price guard and the once-a-day rule live there).
  2. For each market whose current model or challenger is not the original model: that model's day
     (ce.autopilot.challenger.model_step), on fresh prices only.
  3. The failure counter: any failed market or step adds one (in a row and in total) and is logged in the state
     file; the other markets still run. A clean day sets the in-a-row count back to 0.
Weekly part (when 7+ days have passed since ``last_improvement``)
  1. Verify every ledger.
  2. If fewer than 3 failed runs in a row: check each challenger against the switch rule and switch when it holds.
  3. Write autopilot/weekly_<day>.json (models, switch numbers, idea count and the bar it implies, what to do next)
     and set ``last_improvement`` to today.
The improvement itself (fix bugs, test at most one new idea with a plan written first) is a person's or an agent's
work, following docs/AUTOPILOT.md; the weekly file says when it is due. Pretend money only.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from ce.autopilot import challenger as C
from ce.autopilot import models as M
from ce.autopilot import state as S
from ce.config import SETTINGS, Settings
from ce.ledger.ledger import Ledger

log = logging.getLogger(__name__)


def live_settings(live_dir: Path, s: Settings = SETTINGS) -> Settings:
    """Settings whose ledgers, models, cards and page are in ``live_dir`` (clean price data stays in data_dir)."""
    live = Path(live_dir).resolve()
    return replace(s, market="", reports_dir=live, ledger_path=live / "ledger" / "ledger.jsonl",
                   model_root=live / "models")


def _active_models(st: dict, market: str) -> list[tuple[str, str]]:
    m = st["models"].get(market) or {}
    out = []
    if m.get("current") and m["current"] != M.baseline_model(market):
        out.append((m["current"], "current"))
    if m.get("challenger"):
        out.append((m["challenger"], "challenger"))
    return out


def _fail(st: dict, where: str, err: str, today: str) -> None:
    st.setdefault("errors_today", []).append({"where": where, "error": err})
    st["last_failure"] = {"date": today, "where": where, "error": err}


def daily_part(live_dir: Path, s: Settings = SETTINGS, markets=None, update: bool = True,
               today: str | None = None) -> dict:
    from ce.data import store
    from ce.jobs import nightly

    today = today or str(date.today())
    sl = live_settings(live_dir, s)
    st = S.load(live_dir, create=True)
    st["errors_today"] = []
    mk = tuple(markets or nightly.LIVE_MARKETS)
    out: dict = {"date": today, "live_dir": str(Path(live_dir).resolve())}
    if update and os.environ.get("CE_CRYPTO_RAW") and (markets is None or "world_crypto" in mk):
        try:    # crypto prices: newest Binance public daily files into CE_CRYPTO_RAW, then rebuild clean data
            from ce.data import world_crypto

            world_crypto.main([os.environ["CE_CRYPTO_RAW"], "--download", "--daily"])
            out["crypto_data"] = "rebuilt from " + os.environ["CE_CRYPTO_RAW"]
        except Exception as e:
            log.exception("crypto data refresh failed")
            _fail(st, "crypto data", f"{type(e).__name__}: {e}", today)
    try:
        res = nightly.daily(sl, tuple(x for x in mk if x != "world_crypto"), update=update,
                            crypto_watch=markets is None or "world_crypto" in mk)
        out["daily"] = res
        for src, r in res.get("markets", {}).items():
            if r.get("error"):
                _fail(st, src, r["error"], today)
        for name, ok in res.get("ledgers_ok", {}).items():
            if not ok:
                _fail(st, name, "ledger hash chain broken", today)
    except Exception as e:      # the daily job itself broke: log it, keep the state file honest
        log.exception("daily part failed")
        _fail(st, "daily", f"{type(e).__name__}: {e}", today)
    steps = {}
    for market in S.MARKETS:
        act = _active_models(st, market)
        if not act or (markets is not None and market not in mk):
            continue
        try:
            data = store.load(market)
            sm = sl.for_market(market)
            lg = Ledger(sm.ledger_path)
            as_of = pd.Timestamp(pd.to_datetime(data["prices"]["date"]).max())
            fresh = (pd.Timestamp(today) - as_of.normalize()).days <= nightly.MAX_LIVE_AGE_DAYS
            with nightly.heavy_lock(sm):    # one run at a time: no second list or second set of orders
                steps[market] = [C.model_step(mid, market, sm, data, as_of, lg, role, fresh, today)
                                 for mid, role in act]
            v = lg.verify()
            if not v.ok:
                raise RuntimeError(f"ledger verification failed at line {v.bad_line}: {v.reason}")
        except Exception as e:  # skip and log: one market's model step never stops the others
            log.exception("model step failed for %s", market)
            _fail(st, f"models:{market}", f"{type(e).__name__}: {e}", today)
    out["model_steps"] = steps
    errs = st.pop("errors_today")
    last_failure = st.get("last_failure")

    def _write(cur: dict) -> None:   # only the fields the daily part owns, on top of the file as it is now
        cur.pop("errors_today", None)
        if errs:
            cur["failures"] = int(cur.get("failures", 0)) + 1
            cur["failures_total"] = int(cur.get("failures_total", 0)) + 1
            cur["last_failure"] = last_failure
        else:
            cur["failures"] = 0
        cur["last_daily"] = today

    cur = S.update(live_dir, _write)
    out.update({"ok": not errs, "errors": errs, "failures_in_a_row": cur["failures"]})
    return out


def weekly_part(live_dir: Path, s: Settings = SETTINGS, today: str | None = None, force: bool = False) -> dict:
    today = today or str(date.today())
    with S.locked(live_dir):
        return _weekly_locked(live_dir, s, today, force)


def _weekly_locked(live_dir: Path, s: Settings, today: str, force: bool) -> dict:
    from ce.data import store

    st = S.load(live_dir)
    if not force and not S.improvement_due(st, today):
        return {"ran": False, "why": f"last improvement {st.get('last_improvement')}: next one 7 days after it"}
    sl = live_settings(live_dir, s)
    lp = sl.ledger_path
    ledgers = {f.name: Ledger(f).verify().ok for f in sorted(lp.parent.glob(f"{lp.stem}*{lp.suffix}"))}
    healthy = int(st.get("failures", 0)) < S.MAX_FAILURES and all(ledgers.values())
    switches = {}
    for market, m in st["models"].items():
        if not m.get("challenger"):
            continue
        if not healthy:
            switches[market] = {"ok": False, "why": "not checked: failed runs in a row or a broken ledger"}
            continue
        try:
            index = store.load(market).get("index")
        except Exception as e:
            index = None
            log.warning("no index for %s: %s", market, e)
        switches[market] = C.maybe_switch(Ledger(sl.for_market(market).ledger_path), st, market, index, today)
    n = int(st.get("ideas_tried", 0))
    bar_example = M.pass_bar([0.01, -0.01] * 68, n + 1)     # the luck bar a 136-block record faces for the next idea
    rep = {"date": today, "ledgers_ok": ledgers, "healthy": healthy, "failures_in_a_row": st.get("failures", 0),
           "models": st["models"], "switch_checks": switches, "ideas_tried": n,
           "next_idea_luck_bar_sharpe_per_20d_block": bar_example.get("luck_bar_sharpe_per_block"),
           "next_steps": ("Weekly improvement due now (docs/AUTOPILOT.md): fix any bug found this week; test at most "
                          "one new idea from the list, with its plan committed before the run and `ce autopilot "
                          "record-idea` run first; add it as challenger only if it passes."),
           "note": "Pretend money only. Research only, not investment advice."}
    out_dir = Path(live_dir) / "autopilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"weekly_{today}.json").write_text(json.dumps(rep, indent=1, default=str))
    st["last_improvement"] = today
    S.save(live_dir, st)
    return {"ran": True, **rep}


def autopilot(live_dir: Path, s: Settings = SETTINGS, markets=None, update: bool = True, daily_only: bool = False,
              today: str | None = None) -> dict:
    out = {"daily": daily_part(live_dir, s, markets, update, today)}
    if not daily_only:
        try:
            out["weekly"] = weekly_part(live_dir, s, today)
        except Exception as e:
            log.exception("weekly part failed")

            def _fail_weekly(st: dict) -> None:
                st["failures"] = int(st.get("failures", 0)) + 1
                st["failures_total"] = int(st.get("failures_total", 0)) + 1
                st["last_failure"] = {"date": today or str(date.today()), "where": "weekly", "error": str(e)}
            S.update(live_dir, _fail_weekly, create=False)
            out["weekly"] = {"ran": False, "error": f"{type(e).__name__}: {e}"}
    out["ok"] = bool(out["daily"].get("ok")) and not (out.get("weekly") or {}).get("error")
    return out
