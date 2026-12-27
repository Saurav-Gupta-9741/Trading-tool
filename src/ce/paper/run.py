"""Daily runner of the pretend accounts: India and US from the day's logged top 10 list, crypto as WATCH-ONLY from the
monthly rank model's top 5. No broker connection, no real orders. Research only. Not investment advice."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ce.config import DISCLAIMER, Settings
from ce.ledger.ledger import Ledger
from ce.paper import account

log = logging.getLogger(__name__)

CRYPTO = "world_crypto"
CRYPTO_N, CRYPTO_UNIVERSE = 5, 40


def paper_settings(market: str) -> tuple[float | None, str | None]:
    """(start cash, max loss per trade) for the pretend account: config/risk.toml ``paper_start_cash`` and
    ``max_loss_per_trade`` (top level, then the market's section), or CE_PAPER_START_CASH. Unset = 100,000 and no
    max loss (equal weight with the card's stop and target)."""
    from ce.risk.plan import risk_file

    cash = os.getenv("CE_PAPER_START_CASH") or None
    ml = None
    f = risk_file()
    if f.exists():
        try:
            d = tomllib.loads(f.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, OSError):
            d = {}
        for sec in (d, d.get(market) if isinstance(d.get(market), dict) else {}):
            cash = sec.get("paper_start_cash", cash)
            ml = sec.get("max_loss_per_trade", ml)
    try:
        cash = float(cash) if cash is not None else None
    except ValueError:
        cash = None
    return cash, (None if ml is None else str(ml))


def atr_on(prices: pd.DataFrame, day, n: int = 14) -> dict:
    """symbol -> mean true range of the last ``n`` bars up to ``day`` (the engine's ATR)."""
    p = prices[pd.to_datetime(prices["date"]) <= pd.Timestamp(day)].sort_values(["symbol", "date"])
    p = p.groupby("symbol").tail(n + 1)
    out = {}
    for sy, g in p.groupby("symbol"):
        if len(g) < n + 1:
            continue
        pc = g["close"].shift(1)
        tr = pd.concat([g["high"] - g["low"], (g["high"] - pc).abs(), (g["low"] - pc).abs()], axis=1).max(axis=1)
        out[sy] = float(tr.iloc[1:].mean())
    return out


def ranking_for(ledger: Ledger, day: str) -> dict | None:
    rk = [e for e in ledger.events("ranking") if e["payload"].get("decision_date") == day]
    return rk[-1]["payload"] if rk else None


def market_step(source: str, s: Settings, data: dict, day: pd.Timestamp, ledger: Ledger,
                out_dir: Path | None = None) -> dict:
    """The pretend account's daily step for one market (after the nightly job logged the day's ranking)."""
    ds = str(pd.Timestamp(day).date())
    cash, ml = paper_settings(source)
    cfg = account.config_for(source, cash, ml)
    ranked = ranking_for(ledger, ds)
    cards = []
    cdir = out_dir or s.cards_dir
    cf = cdir / f"cards_{ds}.json"
    if cf.exists():
        cards = json.loads(cf.read_text())
    prices = data["prices"]
    sig = account.signals_from_ranked(ranked, cards, atr_on(prices, day), cfg)
    from ce.autopilot.models import baseline_model

    res = account.run_day(ledger, prices, sig, day, cfg, source, data.get("index"), model_id=baseline_model(source))
    res["ranked_today"] = bool(ranked)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"paper_account_{ds}.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def crypto_ranking(data: dict, s: Settings, as_of: pd.Timestamp | None = None) -> dict | None:
    """The monthly rank model's top 5 coins for ``as_of`` (the last day by default), fitted on research rows only
    (the latest 12 months stay locked). WATCH-ONLY: shown with a pretend account, never as a pick."""
    from ce.backtest.walkforward import assert_no_holdout, holdout_start, research_mask
    from ce.models import monthly_rank as mr

    S = replace(s, universe_size=CRYPTO_UNIVERSE, rank_n=CRYPTO_N, holdout_months=12)
    panel = mr.build_panel(data, S)
    as_of = pd.Timestamp(as_of or panel["date"].max())
    td = pd.DatetimeIndex(sorted(pd.to_datetime(data["prices"]["date"]).unique()))
    h = holdout_start(td, S.holdout_months)
    tr = panel[research_mask(panel, h) & panel["y"].notna()]
    tr = tr[tr["date"].isin(set(td[::mr.SAMPLE_EVERY]))]
    assert_no_holdout(tr, h, "crypto watch model")
    if len(tr) < 200:
        return None
    m = mr.fit_lgbm(tr[mr.X_COLS], tr["y"], seed=S.seed)
    today = panel[panel["date"] == as_of].copy()
    if today.empty:
        return None
    today["score"] = np.asarray(m.predict(today[mr.X_COLS]), float)
    top = today.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort").head(CRYPTO_N)
    close = data["prices"][pd.to_datetime(data["prices"]["date"]) == as_of].set_index("symbol")["close"]
    sha = hashlib.sha256(m.booster_.model_to_string().encode()).hexdigest()[:12]
    return {"decision_date": str(as_of.date()), "market": CRYPTO, "n": CRYPTO_N, "hold_days": 20, "watch_only": True,
            "model": "monthly rank (LightGBM on within-day ranked price factors)", "model_sha": sha,
            "trained_until": str(tr["date"].max().date()), "locked_from": str(h.date()),
            "cost_round_trip": 0.004, "entry": "next session's open, equal weight",
            "top": [{"rank": i + 1, "symbol": r["symbol"], "close": round(float(close.get(r["symbol"], np.nan)), 6),
                     "score": round(float(r["score"]), 5)} for i, (_, r) in enumerate(top.iterrows())],
            "note": ("Watch only. In the pre-declared past test this model did not beat simply holding the coins "
                     "equally by more than luck could give."),
            "disclaimer": DISCLAIMER}


def crypto_watch(s: Settings, today: str | None = None) -> dict:
    """Crypto, WATCH-ONLY: log the model's top 5 for the last day (once), then run the pretend account on it."""
    from ce.data import store

    s = s.for_market(CRYPTO)
    data = store.load(CRYPTO)
    ledger = Ledger(s.ledger_path)
    from ce.jobs.nightly import MAX_LIVE_AGE_DAYS

    day = pd.Timestamp(pd.to_datetime(data["prices"]["date"]).max())
    ds = str(day.date())
    now = pd.Timestamp(today or pd.Timestamp.now(tz="UTC").date())
    fresh = (now.normalize() - day.normalize()).days <= MAX_LIVE_AGE_DAYS
    done = [str(e["payload"].get("decision_date")) for e in ledger.events("ranking")]
    # as for India and the US: no list for stale prices (their next open is long past) or for a day older than the
    # newest list (the data went back in time); fills and exits of earlier orders still run
    if ranking_for(ledger, ds) is None and fresh and not (done and ds < max(done)):
        r = crypto_ranking(data, s, day)
        if r is not None:
            r["ledger_hash"] = ledger.append("ranking", r)["hash"]
            s.cards_dir.mkdir(parents=True, exist_ok=True)
            (s.cards_dir / f"ranked_{ds}.json").write_text(json.dumps(r, indent=1, default=str))
    res = market_step(CRYPTO, s, data, day, ledger, s.cards_dir)
    v = ledger.verify()
    res.update({"ledger_ok": v.ok, "ledger_lines": v.lines, "prices_end": ds, "stale_data": not fresh})
    if not v.ok:
        raise RuntimeError(f"ledger verification failed at line {v.bad_line}: {v.reason}")
    return res


def latest_account(cards_dir: Path) -> dict | None:
    files = sorted(Path(cards_dir).glob("paper_account_*.json")) if Path(cards_dir).exists() else []
    return json.loads(files[-1].read_text()) if files else None
