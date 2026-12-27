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
from ce.risk import plan as risk_plan
from ce.ledger.ledger import Ledger

log = logging.getLogger(__name__)


@contextlib.contextmanager
def heavy_lock(s: Settings):
    """One heavy job at a time. An OS lock on the file (flock), not the file's existence: the OS releases it when the
    process dies, so a run killed mid-way (out of memory, a reboot) never blocks the next day's run. The file is
    removed on a clean exit, as before, so older copies of this code that test for the file still see it free."""
    import fcntl

    p = s.data_dir / ".heavy.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    while True:
        fd = os.open(p, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RuntimeError(f"another heavy job is running (lock held on {p})") from None
        try:
            same = os.fstat(fd).st_ino == os.stat(p).st_ino
        except FileNotFoundError:
            same = False
        if same:
            break
        os.close(fd)            # the holder removed the file as we opened it: lock the new one
    try:
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            p.unlink()
        os.close(fd)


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


# The one-sentence honest headline per market, taken from the current results in README.md and
# reports/monthly_rank_plan.md (past tests after 0.4% round-trip costs). Update it when those results change.
HEADLINE_INDIA = ("In past tests (2015 to 2025) this has not beaten simply holding the Nifty 50 after costs, by more "
                  "than luck alone could give.")
MARKETS = {  # how the page names each data source; anything else is shown by its source name
    "real": {"name": "India (NSE)", "currency": "₹", "locale": "en-IN", "bench": "Nifty 50",
             "headline": HEADLINE_INDIA},
    "nse_mirror": {"name": "India (NSE)", "currency": "₹", "locale": "en-IN", "bench": "Nifty 50",
                   "headline": HEADLINE_INDIA},
    "world_us": {"name": "United States", "currency": "$", "locale": "en-US", "bench": "US top-500 equal-weight index",
                 "headline": ("In past tests (2015 to 2025) on the stocks that were really in the S&P 500 at the time, "
                              "the top 10 list did not beat simply holding those same stocks equally after costs, "
                              "and the daily picks lost money.")},
    "world_br": {"name": "Brazil (historical)", "currency": "R$", "locale": "en-US", "bench": "all stocks equally",
                 "historical": True, "past_test": "compare/mr_br2.json",
                 "headline": ("In a past test on 2005 to 2019 prices the top 10 list was only slightly ahead of simply "
                              "holding all stocks equally after costs, a gap luck alone can explain.")},
}
LIVE_MARKETS = ("nse_mirror", "world_us")          # the markets `ce daily` runs every day
HISTORICAL_MARKETS = ("world_br",)                 # past prices only: shown on the page, never given live picks


def recent_gaps(dates, sessions: int = 60, min_missing: int = 3) -> list[dict]:
    """Holes in the last ``sessions`` trading dates: runs of ``min_missing`` or more weekdays with no prices (an
    exchange holiday is one or two). Features such as 1- and 5-day returns span the hole as if it were one day, and
    outcome windows count bars, so the page warns about them."""
    d = pd.DatetimeIndex(sorted(pd.unique(pd.Series(dates))))[-sessions - 1:]
    out = []
    for a, b in zip(d[:-1], d[1:]):
        miss = len(pd.bdate_range(a, b)) - 2
        if miss >= min_missing:
            out.append({"after": str(a.date()), "before": str(b.date()), "missing_weekdays": int(miss)})
    return out


MAX_LIVE_AGE_DAYS = 4   # calendar days: older prices get no new live picks (their next open is long past)


def run_once(data: dict, panel: pd.DataFrame, s: Settings, ledger: Ledger, as_of: pd.Timestamp,
             out_dir: Path | None = None, predict: bool = True) -> dict:
    prices = data["prices"][data["prices"]["date"] <= as_of]
    lm = loop.load_live(s)
    if lm is None or loop.retrain_due(ledger, as_of):
        lm = loop.train_live(panel, s, ledger, prices, reason="monthly" if lm else "first", as_of=as_of)
    n_res = loop.resolve(ledger, prices, s)
    index = data.get("index")
    index = index[pd.to_datetime(index["date"]) <= as_of] if index is not None and len(index) else None
    n_rank_res = loop.resolve_rankings(ledger, prices, s, index)
    drops = loop.apply_decay(ledger, lm, str(as_of.date()))
    n_pm = loop.postmortems(ledger, s.use_llm)
    day = str(as_of.date())
    base = {"as_of": day, "market": s.market, "resolved": n_res, "rankings_resolved": n_rank_res, "decay_events": drops,
            "postmortems": n_pm, "model_trained_until": lm.trained_on_until, "model_uses_holdout": bool(lm.uses_holdout)}
    done_days = {str(e["payload"].get("decision_date", ""))[:10] for e in ledger.events("prediction")}
    if done_days and day < max(done_days) and day not in done_days:
        # The data went back in time (for example a rebuild from fewer files). Predicting an older day now would put
        # a card in the ledger long after its next open, so it is refused; resolving still runs.
        log.warning("data ends %s, before the last predicted day %s: nothing new is predicted", day, max(done_days))
        summary = {**base, "cards": 0, "high": 0, "low": 0, "skipped_for_results": 0, "older_than_ledger": True}
        if out_dir is not None:
            _write_paper(out_dir, day, ledger, s)
        return summary
    if not predict and day not in done_days:
        # The prices are too old: the next open after them happened days ago in the real market, so a pick logged
        # now would not be "logged before the result was known". Resolving still runs.
        log.warning("prices end %s, too old for new live picks", day)
        summary = {**base, "cards": 0, "high": 0, "low": 0, "skipped_for_results": 0, "stale_data": True}
        if out_dir is not None:
            _write_paper(out_dir, day, ledger, s)
        return summary
    if day in done_days:
        # Each day is predicted once. A rerun (for example a retried cron job) must not
        # add a second set of predictions for the same day to the append-only ledger.
        summary = {**base, "cards": 0, "high": 0, "low": 0, "skipped_for_results": 0, "already_predicted": True}
        if out_dir is not None:
            _write_paper(out_dir, day, ledger, s)
        return summary
    # a hole in the data within the last 6 sessions bends the decision day's 1- and 5-day features: flag the cards
    recent = loop.window_gap(pd.DatetimeIndex(sorted(prices["date"].unique()))[-6:])
    cards = loop.predict_day(panel[panel["date"] <= as_of], lm, prices, s, ledger, as_of,
                             results_calendar=data.get("results_calendar"), extra={"data_gap_recent": recent})
    ranked = None
    if not any(e["payload"].get("decision_date") == day for e in ledger.events("ranking")):
        ranked = loop.rank_day(panel[panel["date"] <= as_of], lm, s, as_of)
        if ranked is not None:
            ranked["ledger_hash"] = ledger.append("ranking", ranked)["hash"]
    summary = {**base, "cards": len(cards), "high": int((cards["level"] == "HIGH").sum()) if len(cards) else 0,
               "low": int((cards["level"] == "LOW").sum()) if len(cards) else 0,
               "skipped_for_results": int(((cards["level_before_filters"] != cards["level"])).sum()) if len(cards) else 0,
               "ranked_top": [r["symbol"] for r in ranked["top"]] if ranked else []}
    if out_dir is not None and len(cards):
        out_dir.mkdir(parents=True, exist_ok=True)
        recs = risk_plan.add_path_odds(cards.to_dict("records"), prices, s)
        (out_dir / f"cards_{as_of.date()}.json").write_text(json.dumps(recs, indent=1, default=str))
        shown = [c for c in recs if c["level"] != "NO TRADE"]
        (out_dir / f"cards_{as_of.date()}.txt").write_text("\n".join(card_text(c) for c in shown) or "No HIGH or LOW signals today.\n")
    if out_dir is not None and ranked is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"ranked_{day}.json").write_text(json.dumps({k: v for k, v in ranked.items() if k != "universe"},
                                                               indent=1, default=str))
    if out_dir is not None:
        summary["paper"] = _write_paper(out_dir, day, ledger, s)["trades"]
    return summary


def _write_paper(out_dir: Path, day: str, ledger: Ledger, s: Settings) -> dict:
    sb = loop.paper_scoreboard(ledger, s)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"paper_{day}.json").write_text(json.dumps(sb, indent=1, default=str))
    return sb


def _latest(cdir: Path, stem: str, day: str | None) -> tuple[Path | None, str | None]:
    if day and (cdir / f"{stem}_{day}.json").exists():
        return cdir / f"{stem}_{day}.json", day
    files = sorted(cdir.glob(f"{stem}_*.json")) if cdir.exists() else []
    return (files[-1], files[-1].stem.replace(f"{stem}_", "")) if files else (None, None)


def market_payload(s: Settings, source: str, as_of: pd.Timestamp | None = None, data: dict | None = None) -> dict:
    """Everything the page shows for one market: latest cards, ranked list, paper record and backtest scoreboard."""
    from ce.app import simple_page

    s = s.for_market(source)
    cdir = s.cards_dir
    f, day = _latest(cdir, "cards", str(as_of.date()) if as_of is not None else None)
    cards = json.loads(f.read_text()) if f else []
    fr, _ = _latest(cdir, "ranked", day)
    ranked = json.loads(fr.read_text()) if fr else None
    fp, _ = _latest(cdir, "paper", day)
    paper = json.loads(fp.read_text()) if fp else None
    rp = s.reports_dir / f"backtest_{source}.json"
    rep = json.loads(rp.read_text()) if rp.exists() else None
    src, sp = "", s.data_dir / "clean" / source / "source.parquet"
    if data is not None and "source" in data:
        src = str(data["source"].iloc[0]["source"])
    elif sp.exists():
        src = str(pd.read_parquet(sp).iloc[0]["source"])
    elif rep:
        src = rep.get("source", "")
    note = ""
    trained = (cards[0].get("model_trained_until") if cards else None) or (ranked or {}).get("model_trained_until")
    if trained:
        note = (f"The model has learned from data up to {trained}; "
                "the latest 12 months are kept back for one final honest check.")
    if cards and any(not c.get("path_odds") for c in cards):   # older cards: simulate from prices up to their day
        pp = s.data_dir / "clean" / source / "prices.parquet"
        px = data["prices"] if data is not None else (
            pd.read_parquet(pp, filters=[("symbol", "in", sorted({c["symbol"] for c in cards}))]) if pp.exists() else None)
        cards = risk_plan.add_path_odds(cards, px, s)
    out = simple_page.payload(cards, rep, day, src, note)
    out["risk"] = risk_plan.load_risk(source, s=s).as_dict()
    out["path_check"] = (risk_plan.load_calibration(s).get("markets") or {}).get(source)
    cdir_clean = s.data_dir / "clean" / source
    if data is not None:
        dates, rc = data["prices"]["date"], data.get("results_calendar")
    else:
        cp, rp_ = cdir_clean / "prices.parquet", cdir_clean / "results_calendar.parquet"
        dates = pd.read_parquet(cp, columns=["date"])["date"] if cp.exists() else pd.Series([], dtype="datetime64[ns]")
        rc = pd.read_parquet(rp_) if rp_.exists() else None
    out["gaps"] = recent_gaps(dates) if len(dates) else []
    # The results blackout needs dates announced ahead. If the calendar stops before the signal day it cannot fire.
    last_rc = pd.to_datetime(rc["date"]).max() if rc is not None and len(rc) else None
    out["results_calendar_to"] = None if last_rc is None or pd.isna(last_rc) else str(last_rc.date())
    from ce.paper.run import latest_account

    out.update({"key": source, **MARKETS.get(source, {"name": source, "currency": "", "locale": "en-US", "bench": "index"}),
                "ranked": ranked, "paper": paper, "rank_test": _rank_test(rep),
                "live": live_from_ledger(s), "paper_account": latest_account(cdir)})
    return out


def crypto_watch_payload(s: Settings) -> dict | None:
    """The crypto WATCH-ONLY box: the model's latest top 5 and its pretend account (None if never run)."""
    from ce.paper.run import CRYPTO, latest_account

    cdir = s.for_market(CRYPTO).cards_dir
    acc = latest_account(cdir)
    fr, _ = _latest(cdir, "ranked", None)
    if acc is None and fr is None:
        return None
    return {"key": CRYPTO, "name": "Crypto (watch only)", "currency": "$", "locale": "en-US",
            "ranked": json.loads(fr.read_text()) if fr else None, "paper_account": acc}


def live_from_ledger(s: Settings) -> dict | None:
    """The live forward record of the ranked lists, read from the market's ledger (None if it has no ledger yet)."""
    if not s.ledger_path.exists():
        return None
    return loop.live_record(Ledger(s.ledger_path), s)


def historical_payload(s: Settings, source: str) -> dict:
    """A market with past prices only (Brazil): no cards, no live record, only the past test, clearly marked."""
    from ce.app import simple_page

    out = simple_page.payload([], None, None, "", "")
    out.update({"key": source, **MARKETS.get(source, {"name": source, "currency": "", "locale": "en-US",
                                                      "bench": "index"}),
                "historical": True, "ranked": None, "paper": None, "live": None,
                "rank_test": _monthly_rank_test(s.reports_dir / str(MARKETS.get(source, {}).get("past_test") or "-"))})
    sp = s.data_dir / "clean" / source / "prices.parquet"
    if sp.exists():
        out["prices_end"] = str(pd.read_parquet(sp, columns=["date"])["date"].max().date())
    return out


def _monthly_rank_test(path: Path) -> dict | None:
    """The pre-declared monthly rank test (reports/compare/mr_*.json) at 0.4% costs, in the page's rank_test shape."""
    if not path.exists():
        return None
    rep = json.loads(path.read_text())
    m = (((rep.get("books") or {}).get("cost_0.004")) or {}).get("model") or {}
    if m.get("cagr") is None:
        return None
    vb = m.get("vs_basket") or {}
    return {"start": m.get("start"), "end": m.get("end"), "cagr": m.get("cagr"), "max_dd": m.get("max_dd"),
            "basket_cagr": m.get("basket_cagr"), "basket_max_dd": m.get("basket_max_dd"), "t": vb.get("t"),
            "vs_basket_cagr": vb.get("cagr"), "index_cagr": None, "index_max_dd": None, "alpha_t": vb.get("t"),
            "trades": None, "label": "monthly top 10 (rank model)"}


def _rank_test(rep: dict | None) -> dict | None:
    """The backtest's ranked top-10 result, for the line under the live list (None if the report has none)."""
    rp = (rep or {}).get("ranked_portfolio") or {}
    if rp.get("cagr") is None:
        return None
    blend = (rep.get("settings") or {}).get("rank_blend") or ""
    return {"start": rp.get("start"), "end": rp.get("end"), "cagr": rp.get("cagr"), "max_dd": rp.get("max_dd"),
            "basket_cagr": (rp.get("universe_eq") or {}).get("cagr"), "t": (rp.get("hedged_universe") or {}).get("t"),
            "same_rule": bool(blend), "blend": blend,
            "index_cagr": (rp.get("index") or {}).get("cagr"), "index_max_dd": (rp.get("index") or {}).get("max_dd"),
            "alpha_per_year": rp.get("alpha_per_year"), "alpha_t": rp.get("alpha_t"), "trades": rp.get("trades")}


def page_sources(s: Settings) -> list[str]:
    """Markets with cards on disk: cards/<source>/ folders, plus the original single-market cards/ folder as "real"."""
    root = s.reports_dir / "cards"
    found = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("cards_*.json"))) if root.exists() else []
    if root.exists() and any(root.glob("cards_*.json")) and "nse_mirror" not in found:
        found.insert(0, "real")     # the original India folder; once nse_mirror runs it replaces it (no second tab)
    return found


def write_page(s: Settings, source: str | list | None = None, as_of: pd.Timestamp | None = None,
               data: dict | None = None, out: Path | None = None) -> Path:
    """Rebuild the simple phone page (reports/today.html) with one tab per market. ``source`` None = every market
    with cards on disk; the market named first (or the one just run) is shown first."""
    from ce.app import simple_page

    first = [source] if isinstance(source, str) else list(source or [])
    srcs = first + [x for x in page_sources(s) if x not in first]
    if isinstance(source, str):  # a nightly run: keep the usual order (India, then US) on every page
        srcs = sorted(srcs, key=lambda x: (list(MARKETS).index(x) if x in MARKETS else len(MARKETS), x))
    srcs = [x for x in srcs if x not in HISTORICAL_MARKETS] or ["real"]
    mk = [market_payload(s, x, as_of if x == source else None, data if x == source else None) for x in srcs]
    mk += [historical_payload(s, x) for x in HISTORICAL_MARKETS
           if (s.reports_dir / str(MARKETS[x].get("past_test") or "-")).exists() or (s.data_dir / "clean" / x).exists()]
    try:
        from ce.plans import sip as sip_plan
        sip = sip_plan.plan_payload(s.data_dir)
    except Exception as e:  # the SIP tab must never stop the daily page
        log.warning("SIP tab skipped: %s", e)
        sip = None
    try:
        watch = crypto_watch_payload(s)
    except Exception as e:  # nor the crypto box
        log.warning("crypto watch box skipped: %s", e)
        watch = None
    return simple_page.write(simple_page.page(mk, sip=sip, watch=watch), out or s.reports_dir / "today.html")


def nightly(source: str = "real", s: Settings = SETTINGS, download: bool = False) -> dict:
    s = s.for_market(source)
    with heavy_lock(s):
        if download and source == "real":
            store.save(store.build_real(), "real")
        data = store.load(source)
        panel = build_panel(data, s)
        ledger = Ledger(s.ledger_path)
        as_of = panel["date"].max()
        age = int((pd.Timestamp.now().normalize() - as_of.normalize()).days)
        summary = run_once(data, panel, s, ledger, as_of, s.cards_dir, predict=age <= MAX_LIVE_AGE_DAYS)
        try:    # the pretend account (no broker, no real orders) must never stop the nightly record
            from ce.paper import run as paper_run

            pa = paper_run.market_step(source, s, data, as_of, ledger, s.cards_dir)
            summary["paper_account"] = {"today": pa.get("today"), "value": (pa.get("tool") or {}).get("value"),
                                        "verdict": pa.get("verdict")}
        except Exception as e:
            log.exception("paper account step failed for %s", source)
            summary["paper_account"] = {"error": f"{type(e).__name__}: {e}"}
        summary["ledger"] = str(s.ledger_path)
        summary["data_age_days"] = int((pd.Timestamp.now().normalize() - as_of.normalize()).days)
        summary["data_gaps"] = recent_gaps(data["prices"]["date"])
        summary["page"] = str(write_page(s, source, as_of, data))
        if as_of.weekday() == 4:
            wk = loop.weekly_metrics(ledger)
            stem = f"weekly_{source}_{as_of.date()}" if s.market else f"weekly_{as_of.date()}"
            (s.reports_dir / f"{stem}.json").write_text(json.dumps(wk, indent=1, default=str))
        v = ledger.verify()
        summary["ledger_ok"], summary["ledger_lines"] = v.ok, v.lines
        if not v.ok:
            raise RuntimeError(f"ledger verification failed at line {v.bad_line}: {v.reason}")
        return summary


def update_data(source: str) -> str:
    """Refresh one live market's clean data from its local mirror clone, if the mirror is set in the environment:
    CE_MIRROR (India, a clone of nse-data-bank) or CE_US_MIRROR (US, a clone of us_stocks; CE_US_EARNINGS_DB optional).
    Without it the data already in data/clean/<source> is used. Returns what was done, in plain words."""
    import subprocess

    env = {"nse_mirror": "CE_MIRROR", "world_us": "CE_US_MIRROR"}.get(source)
    folder = os.environ.get(env or "", "")
    if not folder:
        return f"{env or source} not set: using the data already on disk"
    subprocess.run(["git", "-C", folder, "pull", "--ff-only", "--quiet"], check=True)
    if source == "nse_mirror":
        from ce.data import bhav_mirror

        d = bhav_mirror.build(Path(folder) / "data", start="2010-01-01", top=150)
        d.pop("_info", None)
        store.save(d, "nse_mirror")
    else:
        from ce.data import world

        world.main([folder, "--source", source, "--top", "500"])
        if os.environ.get("CE_US_EARNINGS_DB"):
            from ce.data import earnings_dates

            earnings_dates.main([os.environ["CE_US_EARNINGS_DB"], source])
    return f"pulled {folder} and rebuilt data/clean/{source}"


def daily(s: Settings = SETTINGS, markets=LIVE_MARKETS, update: bool = True, crypto_watch: bool = True) -> dict:
    """The whole daily run in one call (`ce daily`, scripts/daily.sh): for each live market, refresh its data (when
    its mirror is set), run the nightly job, then rebuild reports/today.html with every market and check every
    ledger. A market that fails does not stop the others; ``ok`` is False if any failed or a ledger is broken."""
    out, ok = {"markets": {}}, True
    for src in markets:
        r: dict = {}
        try:
            if not (s.data_dir / "clean" / src / "prices.parquet").exists() and not (
                    update and os.environ.get({"nse_mirror": "CE_MIRROR", "world_us": "CE_US_MIRROR"}.get(src, "-"))):
                r = {"skipped": f"no data in {s.data_dir / 'clean' / src} and no mirror set"}
            else:
                r["data"] = update_data(src) if update else "not updated (--no-update)"
                r.update(nightly(src, s))
        except Exception as e:      # keep going: one market's failure must not block the other's run
            log.exception("daily run failed for %s", src)
            r["error"] = f"{type(e).__name__}: {e}"
            ok = False
        out["markets"][src] = r
    if crypto_watch:
        try:    # crypto is WATCH-ONLY: a pretend account on the model's top 5, never picks
            from ce.paper import run as paper_run

            if (s.data_dir / "clean" / paper_run.CRYPTO / "prices.parquet").exists():
                with heavy_lock(s):     # one run at a time, as for India and the US
                    c = paper_run.crypto_watch(s)
                out["markets"][paper_run.CRYPTO] = {"watch_only": True, "today": c.get("today"),
                                                    "prices_end": c.get("prices_end")}
        except Exception as e:
            log.exception("crypto watch failed")
            out["markets"]["world_crypto"] = {"error": f"{type(e).__name__}: {e}"}
            ok = False
    out["page"] = str(write_page(s))
    lp = s.ledger_path
    ledgers = {}
    for f in sorted(lp.parent.glob(f"{lp.stem}*{lp.suffix}")):
        v = Ledger(f).verify()
        ledgers[f.name] = v.ok
        ok &= v.ok
    out["ledgers_ok"], out["ok"] = ledgers, ok
    return out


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
        out.append(run_once(data, panel, s, ledger, pd.Timestamp(d), s.cards_dir))
        log.info("replay %s %s", d, out[-1])
    return out
