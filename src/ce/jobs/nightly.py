"""Nightly pipeline. One heavy job at a time (lock file), resolve before predicting, ledger verified at the end."""
from __future__ import annotations

import contextlib
import json
import logging
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ce.backtest.engine import build_panel
from ce.config import DISCLAIMER, SETTINGS, Settings
from ce.data import store
from ce.learning import loop
from ce.ledger.ledger import Ledger

log = logging.getLogger(__name__)


@contextlib.contextmanager
def heavy_lock(s: Settings):
    p = s.data_dir / ".heavy.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"another heavy job is running (remove {p} if it crashed)")
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        p.unlink(missing_ok=True)


def card_text(c: dict) -> str:
    return (f"{c['symbol']}  |  {c['level']} ({c['checks_agree']}/{c['checks_active']} checks agree)  |  "
            f"Odds: {c['odds']:.0%} (calibrated)\n"
            f"Entry zone: {c['entry_zone'][0]:,.2f}-{c['entry_zone'][1]:,.2f}   Stop: {c['stop']:,.2f}   "
            f"Target: {c['target']:,.2f}   20-day range (80%): {c['range_20d_80pct'][0]:,.2f}-{c['range_20d_80pct'][1]:,.2f}\n"
            f"Typical holding time: {c['holding_days']}\nWhy: {c['why']}\n"
            + ("Note: market volatility is high, so the paper portfolio takes no new entries today.\n" if c.get("vix_pause") else "")
            + "Track record of HIGH signals so far: "
            + (f"{c['track_record_high']['hit_rate']:.0%} (n={c['track_record_high']['n']})" if c['track_record_high']['n'] else "none resolved yet")
            + f"\n{DISCLAIMER}\n")


def run_once(data: dict, panel: pd.DataFrame, s: Settings, ledger: Ledger, as_of: pd.Timestamp,
             out_dir: Path | None = None) -> dict:
    prices = data["prices"][data["prices"]["date"] <= as_of]
    lm = loop.load_live(s)
    if lm is None or loop.retrain_due(ledger, as_of):
        lm = loop.train_live(panel, s, ledger, prices, reason="monthly" if lm else "first", as_of=as_of)
    n_res = loop.resolve(ledger, prices, s)
    drops = loop.apply_decay(ledger, lm, str(as_of.date()))
    n_pm = loop.postmortems(ledger, s.use_llm)
    day = str(as_of.date())
    if any(str(e["payload"].get("decision_date", ""))[:10] == day for e in ledger.events("prediction")):
        # Each day is predicted once. A rerun (for example a retried cron job) must not
        # add a second set of predictions for the same day to the append-only ledger.
        return {"as_of": day, "resolved": n_res, "decay_events": drops, "postmortems": n_pm,
                "cards": 0, "high": 0, "low": 0, "skipped_for_results": 0, "already_predicted": True}
    cards = loop.predict_day(panel[panel["date"] <= as_of], lm, prices, s, ledger, as_of,
                             results_calendar=data.get("results_calendar"))
    summary = {"as_of": str(as_of.date()), "resolved": n_res, "decay_events": drops, "postmortems": n_pm,
               "cards": len(cards), "high": int((cards["level"] == "HIGH").sum()) if len(cards) else 0,
               "low": int((cards["level"] == "LOW").sum()) if len(cards) else 0,
               "skipped_for_results": int(((cards["level_before_filters"] != cards["level"])).sum()) if len(cards) else 0}
    if out_dir is not None and len(cards):
        out_dir.mkdir(parents=True, exist_ok=True)
        recs = cards.to_dict("records")
        (out_dir / f"cards_{as_of.date()}.json").write_text(json.dumps(recs, indent=1, default=str))
        shown = [c for c in recs if c["level"] != "NO TRADE"]
        (out_dir / f"cards_{as_of.date()}.txt").write_text("\n".join(card_text(c) for c in shown) or "No HIGH or LOW signals today.\n")
    return summary


def write_page(s: Settings, source: str, as_of: pd.Timestamp | None = None, data: dict | None = None) -> Path:
    """Rebuild the simple phone page (reports/today.html) from the latest cards and the latest backtest report."""
    from ce.app import simple_page

    cdir = s.reports_dir / "cards"
    files = sorted(cdir.glob("cards_*.json")) if cdir.exists() else []
    if as_of is not None and (cdir / f"cards_{as_of.date()}.json").exists():
        f = cdir / f"cards_{as_of.date()}.json"
    else:
        f = files[-1] if files else None
    cards = json.loads(f.read_text()) if f else []
    day = f.stem.replace("cards_", "") if f else None
    rp = s.reports_dir / f"backtest_{source}.json"
    rep = json.loads(rp.read_text()) if rp.exists() else None
    src = ""
    if data is not None and "source" in data:
        src = str(data["source"].iloc[0]["source"])
    elif rep:
        src = rep.get("source", "")
    note = ""
    if cards and cards[0].get("model_trained_until"):
        note = (f"The model has learned from data up to {cards[0]['model_trained_until']}; "
                "the latest 12 months are kept back for one final honest check.")
    return simple_page.write(simple_page.payload(cards, rep, day, src, note), s.reports_dir / "today.html")


def nightly(source: str = "real", s: Settings = SETTINGS, download: bool = False) -> dict:
    with heavy_lock(s):
        if download and source == "real":
            store.save(store.build_real(), "real")
        data = store.load(source)
        panel = build_panel(data, s)
        ledger = Ledger(s.ledger_path)
        as_of = panel["date"].max()
        summary = run_once(data, panel, s, ledger, as_of, s.reports_dir / "cards")
        summary["page"] = str(write_page(s, source, as_of, data))
        if as_of.weekday() == 4:
            wk = loop.weekly_metrics(ledger)
            (s.reports_dir / f"weekly_{as_of.date()}.json").write_text(json.dumps(wk, indent=1, default=str))
        v = ledger.verify()
        summary["ledger_ok"], summary["ledger_lines"] = v.ok, v.lines
        if not v.ok:
            raise RuntimeError(f"ledger verification failed at line {v.bad_line}: {v.reason}")
        return summary


def replay(data: dict, s: Settings, days: int, end: pd.Timestamp | None = None) -> list[dict]:
    """Paper-trading simulation of the nightly loop over past days (for the demo and for testing the learning loop).
    Uses a separate ledger; each night only sees data up to that night."""
    panel = build_panel(data, s)
    from ce.backtest.walkforward import holdout_start

    h = holdout_start(panel["date"], s.holdout_months)
    dates = sorted(d for d in panel["date"].unique() if d < (end or h))
    ledger = Ledger(s.ledger_path)
    out = []
    for d in dates[-days:]:
        out.append(run_once(data, panel, s, ledger, pd.Timestamp(d), s.reports_dir / "cards"))
        log.info("replay %s %s", d, out[-1])
    return out
