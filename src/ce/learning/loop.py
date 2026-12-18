"""The learning agent loop (plan section 9), run nightly:

  observe -> predict + log -> resolve matured predictions -> score models and checks -> adapt -> explain

Adaptation is pre-registered and automatic (monthly walk-forward retrain + recalibration, Beta-binomial auto-drop of
decayed checks). Every adaptation is a `model_change` event in the ledger, so whether the engine is improving can be
checked from the ledger alone.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ce.backtest.walkforward import effective_embargo, holdout_start, inner_split, research_mask
from ce.config import DISCLAIMER, Settings
from ce.confidence import checks as ck
from ce.confidence.conformal import PriceRange, reliability
from ce.confidence.lookalike import LookalikeIndex
from ce.confidence.scoring import Stacker, thresholds
from ce.features.relative import feature_cols, fit_primary, is_regression, train_target
from ce.learning.tuning import POOL_COLS, Recalibrator, Rules, in_regime, ranking_skill, tune
from ce.features.technical import FEATURES
from ce.labels.triple_barrier import triple_barrier
from ce.learning.decay import DecayState
from ce.ledger.ledger import Ledger
from ce.models import ensemble as ens
from ce.models import lgbm
from ce.models.paths import path_check
from ce.risk.filters import results_blackout

log = logging.getLogger(__name__)
VOTING = ["paths", "lookalike", "llm_judge", "smart_money", "cross_market"]


@dataclass
class LiveModel:
    trained_on_until: str
    primary: object
    stacker: Stacker
    price_range: PriceRange
    thr_low: float
    thr_high: float
    base: float
    backtest_rates: dict
    cols: list
    median_hold: float
    uses_holdout: bool
    high_frac: float | None = None   # learned signal rules (None = use settings)
    low_frac: float | None = None
    rules: dict | None = None
    recal: object | None = None      # re-maps raw odds to the real record of resolved signals
    regime: str = "any"
    specialists: dict | None = None  # learned smart-money / cross-market checks (None = old hand rules)
    vote_margins: dict | None = None  # learned vote margins per check (None = fixed 0.03)
    skill: dict | None = None        # ranking-skill check; skill["ok"] False -> HIGH/LOW become NO TRADE


def _model_dir(s: Settings) -> Path:
    p = s.data_dir / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def final_check_done(ledger: Ledger) -> bool:
    return any(True for _ in ledger.events("final_check"))


def train_live(panel: pd.DataFrame, s: Settings, ledger: Ledger, prices: pd.DataFrame, reason: str,
               as_of: pd.Timestamp | None = None) -> LiveModel:
    """Train on all resolved research rows. Before the final check, rows in the locked holdout are excluded."""
    as_of = as_of or panel["date"].max()
    df = panel[panel["in_universe"] & panel["label"].notna() & panel["atr"].notna() & (panel["label_end"] <= as_of)].copy()
    use_holdout = final_check_done(ledger)
    if not use_holdout:
        df = df[research_mask(df, holdout_start(panel["date"], s.holdout_months))]
    df = df.reset_index(drop=True)
    tdays = pd.DatetimeIndex(sorted(prices["date"].unique()))
    fit_idx, cal_idx = inner_split(df, df.index.to_numpy(), 12, effective_embargo(s.embargo_days, s.horizon), tdays)
    fit, cal = df.loc[fit_idx], df.loc[cal_idx].copy()
    cols = feature_cols(FEATURES, df, s)
    if s.ensemble:
        assert not is_regression(s), "ensemble supports only the barrier target"
        m_a = ens.fit_primary(fit[cols], train_target(fit, s), s)
        ens.calibrate_primary(m_a, cal[cols], train_target(cal, s))
        cal["p_primary"] = ens.predict_primary(m_a, cal[cols])
    else:
        m_a = fit_primary(fit[cols], fit, s, s.seed)
        cal["p_primary"] = lgbm.predict(m_a, cal[cols])
    cal["candidate"] = (cal.groupby("date")["p_primary"].rank(ascending=False, method="first") <= s.candidates_per_day).to_numpy()
    base = float(fit["label"].mean())
    la = LookalikeIndex().fit(fit, cal["date"].min())
    sp_cal = ck.fit_specialists(fit, s) if s.learned_checks else None
    cal, margins = score_candidates(cal, base, la, prices, s, specialists=sp_cal, return_margins=True)
    sp_live = ck.fit_specialists(df, s) if s.learned_checks else None
    rates = {c: float(cal.loc[cal[f"v_{c}"] == 1, "label"].mean()) for c in VOTING if (cal[f"v_{c}"] == 1).sum() >= 30}
    st = Stacker({c: 1.0 for c in VOTING} | {"llm_judge": 1.0 if s.use_llm else 0.0}).fit(cal)
    cal_prob = st.prob(cal)
    thr_low, thr_high, be = thresholds(cal, cal_prob, s.target_precision)
    rules = Rules(thr_high - be, s.high_frac, s.low_frac, "settings", 0)
    n_act = sum(1 for c in VOTING if st.active.get(c, 0) > 0)
    pool = cal.assign(prob_raw=cal_prob, n_active=n_act,
                      agree=sum((cal[f"v_{c}"] == 1).astype(int) * (st.active.get(c, 0) > 0) for c in VOTING))
    pool = pool[pool["candidate"].astype(bool)]
    cal_pool = pool
    live = outcomes_frame(ledger)
    if not live.empty and {"odds_raw", "r_mult", "checks_agree", "checks_active"} <= set(live.columns):
        live = live[pd.to_datetime(live["exit_date"]) < as_of]
        pool = pd.concat([pool, pd.DataFrame({
            "date": pd.to_datetime(live["decision_date"]), "prob_raw": live["odds_raw"], "agree": live["checks_agree"],
            "n_active": live["checks_active"], "candidate": True, "r_mult": live["r_mult"], "label": live["label"],
            "vix_pct": live.get("vix_pct"), "idx_above_ma200": live.get("idx_above_ma200")})], ignore_index=True)
    skill = None
    if s.skill_gate:
        live_pool = pool.iloc[len(cal_pool):]
        sk = (ranking_skill(live_pool["prob_raw"].to_numpy(float), live_pool["label"].to_numpy(float), "live_ledger",
                            s.skill_min_n, s.skill_z, dates=live_pool["date"].to_numpy(), block=s.horizon) if len(live_pool) >= s.skill_min_n else
              ranking_skill(cal_pool["prob_raw"].to_numpy(float), cal_pool["label"].to_numpy(float), "calibration",
                            s.skill_min_n, s.skill_z, dates=cal_pool["date"].to_numpy(), block=s.horizon))
        skill = sk.as_dict()
    recal = Recalibrator(s.recalibrate_min_n).fit(pool["prob_raw"].to_numpy(float), pool["label"].to_numpy(float))
    pool = pool.assign(prob=recal.transform(pool["prob_raw"].to_numpy(float)))
    for c in POOL_COLS:
        if c not in pool:
            pool[c] = np.nan
    if s.tune_levels:
        rules = tune(pool[POOL_COLS], be, s)
        if s.target_precision is None:
            thr_high = be + rules.margin
    if s.ensemble:
        primary = ens.share_calibration(ens.fit_primary(df[cols], train_target(df, s), s), m_a)
    else:
        primary = fit_primary(df[cols], df, s, s.seed)
    pr = PriceRange(0.8).fit(fit[cols], fit["fwd_ret"], cal[cols], cal["fwd_ret"], s.seed, ens.make_regressor(s))
    lm = LiveModel(str(df["date"].max().date()), primary, st, pr, thr_low, thr_high, base, rates, cols,
                   float(df.loc[df["label"] == 1, "hold_days"].median()), use_holdout,
                   rules.high_frac, rules.low_frac, rules.as_dict(), recal, rules.regime, sp_live, margins, skill)
    blob = pickle.dumps(lm)
    h = hashlib.sha256(blob).hexdigest()
    path = _model_dir(s) / f"model_{h[:12]}.pkl"
    path.write_bytes(blob)
    (_model_dir(s) / "current.txt").write_text(path.name)
    ledger.append("model_change", {"event": "retrain", "reason": reason, "as_of": str(as_of.date()), "model_file": path.name, "sha256": h,
                                   "trained_on_until": lm.trained_on_until, "uses_holdout": use_holdout,
                                   "thr_low": thr_low, "thr_high": thr_high, "check_backtest_rates": rates, "rules": rules.as_dict(),
                                   "skill": skill,
                                   "stacker_weights": st.weights(),
                                   "vote_margins": None if margins is None else {k: (None if not np.isfinite(v) else v)
                                                                                 for k, v in margins.items()},
                                   "specialists": None if sp_live is None else {k: v.coefs() for k, v in sp_live.items()}})
    return lm


def load_live(s: Settings) -> LiveModel | None:
    cur = _model_dir(s) / "current.txt"
    if not cur.exists():
        return None
    return pickle.loads((_model_dir(s) / cur.read_text().strip()).read_bytes())


def score_candidates(part: pd.DataFrame, base: float, la: LookalikeIndex, prices: pd.DataFrame, s: Settings,
                     dropped: set | None = None, specialists: dict | None = None, margins: dict | None = None,
                     return_margins: bool = False):
    """Score every check on the top-K candidates and set the votes. With learned specialists, ``margins`` None means
    learn them from this block's candidate scores (training only); live scoring passes the stored ones."""
    import zlib

    dropped = dropped or set()
    part = part.copy()
    from ce.confidence.scoring import logit

    part["s_primary"] = logit(part["p_primary"])
    for c in VOTING:
        part[f"s_{c}"], part[f"v_{c}"] = 0.0, 0.0
    part["p_paths"], part["la_win"] = np.nan, np.nan
    sub = part[part["candidate"]]
    la_base = la.base
    if len(sub):
        px = {k: g.sort_values("date") for k, g in prices[prices["symbol"].isin(sub["symbol"].unique())].groupby("symbol")}
        pp = []
        for sy, d, a in zip(sub["symbol"], sub["date"], sub["atr"]):
            g = px[sy][px[sy]["date"] <= d]
            rng = np.random.default_rng(zlib.crc32(f"{sy}|{d}".encode()))
            pp.append(path_check(g["open"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy(),
                                 a, s.horizon, s.target_atr, s.stop_atr, base, rng, s.paths_initial, s.paths_max)[0])
        pp = np.array(pp)
        part.loc[sub.index, "p_paths"] = pp
        part.loc[sub.index, "s_paths"] = np.nan_to_num(pp - base)
        q = la.query(sub)
        part.loc[sub.index, "la_win"] = q["la_win"]
        part.loc[sub.index, "s_lookalike"] = np.nan_to_num(q["la_win"].to_numpy() - la_base)
    part, margins = ck.apply_votes(part, {"paths": base, "lookalike": la_base}, s, specialists, margins)
    for c in dropped:
        part[f"v_{c}"] = 0.0
    return (part, margins) if return_margins else part


WHY = {"paths": ("simulated futures favour the target", "simulated futures favour the stop"),
       "lookalike": ("similar past setups mostly worked", "similar past setups mostly failed"),
       "smart_money": ("delivery and volume show accumulation", "delivery and volume show distribution"),
       "cross_market": ("market and sector trend supportive", "market or sector trend against"),
       "llm_judge": ("news and debate judge supportive", "news and debate judge against")}


def explain(row) -> str:
    pro = [WHY[c][0] for c in VOTING if row.get(f"v_{c}", 0) == 1]
    con = [WHY[c][1] for c in VOTING if row.get(f"v_{c}", 0) == -1]
    txt = ("For: " + "; ".join(pro)) if pro else "No check is clearly supportive"
    if con:
        txt += ". Against: " + "; ".join(con)
    return txt + "."


def current_drops(ledger: Ledger) -> set:
    dropped: set = set()
    for e in ledger.events("model_change"):
        p = e["payload"]
        if p.get("event") == "drop":
            dropped.add(p["check"])
        elif p.get("event") == "restore":
            dropped.discard(p["check"])
    return dropped


def track_record(ledger: Ledger, level: str = "HIGH") -> tuple[float | None, int]:
    preds = {e["hash"]: e["payload"] for e in ledger.events("prediction")}
    ys = [e["payload"]["label"] for e in ledger.events("outcome") if preds.get(e["payload"]["prediction"], {}).get("level") == level]
    return (float(np.mean(ys)) if ys else None), len(ys)


def predict_day(panel: pd.DataFrame, lm: LiveModel, prices: pd.DataFrame, s: Settings, ledger: Ledger,
                as_of: pd.Timestamp | None = None, log_it: bool = True,
                results_calendar: pd.DataFrame | None = None) -> pd.DataFrame:
    as_of = as_of or panel["date"].max()
    today = panel[(panel["date"] == as_of) & panel["in_universe"] & panel["atr"].notna()].copy()
    if today.empty:
        return today
    today["p_primary"] = ens.predict_primary(lm.primary, today[lm.cols])
    today["candidate"] = (today["p_primary"].rank(ascending=False, method="first") <= s.candidates_per_day).to_numpy()
    lib = panel[panel["in_universe"] & panel["label"].notna()]
    if not lm.uses_holdout:
        lib = lib[research_mask(lib, holdout_start(panel["date"], s.holdout_months))]
    la = LookalikeIndex().fit(lib, as_of)
    dropped = current_drops(ledger)
    today = score_candidates(today, lm.base, la, prices, s, dropped, specialists=getattr(lm, "specialists", None),
                             margins=getattr(lm, "vote_margins", None))
    lm.stacker.active.update({c: 0.0 for c in dropped})
    today["prob_raw"] = lm.stacker.prob(today)
    rc = getattr(lm, "recal", None)
    today["prob"] = rc.transform(today["prob_raw"].to_numpy(float)) if rc is not None else today["prob_raw"]
    n_active = sum(1 for c in VOTING if lm.stacker.active.get(c, 0) > 0)
    today["agree"] = sum((today[f"v_{c}"] == 1).astype(int) * (lm.stacker.active.get(c, 0) > 0) for c in VOTING)
    today["n_active"] = n_active
    today["level"] = ck.signal_levels(today["prob"].to_numpy(), today["agree"].to_numpy(), n_active, lm.thr_high,
                                      lm.thr_low, lm.high_frac or s.high_frac, lm.low_frac or s.low_frac,
                                      today["candidate"].to_numpy(bool))
    today.loc[~in_regime(today, getattr(lm, "regime", "any")) & today["level"].isin(["HIGH", "LOW"]), "level"] = "NO TRADE"
    sk = getattr(lm, "skill", None)
    if sk is not None and not sk.get("ok", True):
        today.loc[today["level"].isin(["HIGH", "LOW"]), "level"] = "NO TRADE"
    # results blackout: a HIGH or LOW signal becomes NO TRADE when results are due within N trading days
    today["level_model"] = today["level"]
    today["results_due_soon"] = results_blackout(today, results_calendar, s.results_blackout_days,
                                                 panel.loc[panel["date"] <= as_of, "date"].unique())
    today.loc[today["results_due_soon"] & today["level"].isin(["HIGH", "LOW"]), "level"] = "NO TRADE"
    vix = today["vix_pct"] if "vix_pct" in today else pd.Series(np.nan, index=today.index)
    mid, lo, hi = lm.price_range.interval(today[lm.cols])
    if s.ev_filter:
        today.loc[(today["level"] == "HIGH").to_numpy() & ~(np.asarray(mid) > s.cost_round_trip), "level"] = "NO TRADE"
    hit, n_hit = track_record(ledger)
    cards = []
    for (i, r), m, a, b in zip(today.iterrows(), mid, lo, hi):
        if not r["candidate"]:
            continue
        c = float(r["close"])
        card = {"symbol": r["symbol"], "decision_date": str(as_of.date()), "level": r["level"], "close": round(c, 2),
                "odds": round(float(r["prob"]), 4), "odds_raw": round(float(r["prob_raw"]), 4),
                "vix_pct": None if not np.isfinite(r.get("vix_pct", np.nan)) else round(float(r["vix_pct"]), 4),
                "idx_above_ma200": None if not np.isfinite(r.get("idx_above_ma200", np.nan)) else int(r["idx_above_ma200"]), "checks_agree": int(r["agree"]), "checks_active": n_active,
                "entry_zone": [round(c - 0.2 * r["atr"], 2), round(c + 0.2 * r["atr"], 2)],
                "stop": round(c - s.stop_atr * r["atr"], 2), "target": round(c + s.target_atr * r["atr"], 2),
                "range_20d_80pct": [round(c * np.exp(a), 2), round(c * np.exp(b), 2)],
                "holding_days": f"{max(1, int(lm.median_hold * 0.6))}-{s.horizon} trading days",
                "atr": round(float(r["atr"]), 4),
                "votes": {k: int(r[f"v_{k}"]) for k in VOTING}, "why": explain(r),
                "level_before_filters": r["level_model"], "results_due_soon": bool(r["results_due_soon"]),
                "vix_pause": bool(np.isfinite(vix.loc[i]) and vix.loc[i] > s.vix_pause_pct),
                "track_record_high": {"hit_rate": hit, "n": n_hit}, "model_trained_until": lm.trained_on_until,
                "disclaimer": DISCLAIMER}
        if log_it:
            card["ledger_hash"] = ledger.record_prediction(card)
        cards.append(card)
    return pd.DataFrame(cards)


def resolve(ledger: Ledger, prices: pd.DataFrame, s: Settings) -> int:
    """Append an outcome for every open prediction whose 20-day window is now complete. A stock that stopped trading
    is closed at its last price once the market has traded more than a full horizon past its last bar (the same rule
    as the backtest labels), so failed stocks do not drop out of the live track record."""
    n = 0
    tdays = pd.DatetimeIndex(sorted(prices["date"].unique()))
    gone_before = tdays[-s.horizon - 1] if len(tdays) > s.horizon else None
    # circuit locks handled as in the backtest labels (build_panel -> label_panel) when label_lock_aware is on
    lock = None
    if getattr(s, "label_lock_aware", False):
        from ce.backtest.portfolio import LOCK_RANGE_FRAC
        lock = getattr(s, "lock_range_frac", None) or LOCK_RANGE_FRAC
    for e in ledger.open_predictions():
        p = e["payload"]
        g = prices[prices["symbol"] == p["symbol"]].sort_values("date").reset_index(drop=True)
        d = pd.Timestamp(p["decision_date"])
        pos = g.index[g["date"] == d]
        if len(pos) == 0:
            continue
        t = pos[0]
        ended = t + s.horizon >= len(g)
        if ended and (gone_before is None or not g["date"].iloc[-1] < gone_before):
            continue
        win = g.iloc[t: t + s.horizon + 1].reset_index(drop=True)
        atr = pd.Series(np.r_[p["atr"], np.full(len(win) - 1, np.nan)])
        lab = triple_barrier(win, atr, s.horizon, s.target_atr, s.stop_atr, s.cost_round_trip, ended=ended,
                             lock_frac=lock).iloc[0]
        if not np.isfinite(lab["label"]):       # e.g. a locked entry day under label_lock_aware: no trade, no outcome
            continue
        ledger.record_outcome(e["hash"], {"label": int(lab["label"]), "ret_net": float(lab["ret_net"]),
                                          "r_mult": float(lab["r_mult"]), "exit_date": str(pd.Timestamp(lab["exit_date"]).date()),
                                          "level": p["level"]})
        n += 1
    return n


def outcomes_frame(ledger: Ledger) -> pd.DataFrame:
    preds = {e["hash"]: e["payload"] for e in ledger.events("prediction")}
    rows = []
    for e in ledger.events("outcome"):
        p = preds.get(e["payload"]["prediction"])
        if p:
            rows.append({**{k: p[k] for k in ("symbol", "decision_date", "level", "odds")},
                         **{k: p[k] for k in ("checks_agree", "checks_active", "odds_raw", "vix_pct", "idx_above_ma200") if k in p},
                         **{f"v_{k}": v for k, v in p["votes"].items()}, **e["payload"]})
    return pd.DataFrame(rows)


def weekly_metrics(ledger: Ledger) -> dict:
    df = outcomes_frame(ledger)
    if df.empty:
        return {"n": 0}
    out = {"n": len(df), "levels": {}, "checks": {}}
    for lv, g in df.groupby("level"):
        out["levels"][lv] = {"n": len(g), "hit_rate": float(g["label"].mean()), "avg_R": float(g["r_mult"].mean())}
    for c in VOTING:
        m = df[f"v_{c}"] == 1
        out["checks"][c] = {"n_support": int(m.sum()), "hit_rate": float(df.loc[m, "label"].mean()) if m.any() else None}
    _, ece = reliability(df["odds"].to_numpy(float), df["label"].to_numpy(float), bins=5)
    out["calibration_ece_pp"] = ece
    return out


def apply_decay(ledger: Ledger, lm: LiveModel, when: str) -> list:
    df = outcomes_frame(ledger)
    st = DecayState(backtest_rate=dict(lm.backtest_rates))
    for c in current_drops(ledger):
        st.dropped[c] = "earlier"
    events = []
    if df.empty:
        return events
    for c in VOTING:
        m = df[f"v_{c}"] == 1
        was = c in st.dropped
        now = st.evaluate(c, int(df.loc[m, "label"].sum()), int(m.sum()), when)
        if now != was:
            ev = st.history[-1]
            ledger.append("model_change", {**ev, "test": ev["event"], "event": "drop" if now else "restore", "check": c})
            events.append(ev)
    return events


def postmortems(ledger: Ledger, use_llm: bool = False) -> int:
    """A short post-mortem for every wrong HIGH signal (template now; LLM text when the LLM layer is on)."""
    done = {e["payload"]["outcome"] for e in ledger.events("postmortem")}
    preds = {e["hash"]: e["payload"] for e in ledger.events("prediction")}
    n = 0
    for e in ledger.events("outcome"):
        p = preds.get(e["payload"]["prediction"], {})
        if p.get("level") == "HIGH" and e["payload"]["label"] == 0 and e["hash"] not in done:
            text = (f"{p['symbol']} HIGH on {p['decision_date']} at odds {p['odds']:.0%} did not reach target "
                    f"(exit {e['payload']['exit_date']}, {e['payload']['r_mult']:+.2f}R). Reasons given: {p['why']}")
            if use_llm:
                from ce.llm.explain import postmortem_text

                text = postmortem_text(p, e["payload"]) or text
            ledger.append("postmortem", {"outcome": e["hash"], "prediction": e["payload"]["prediction"], "text": text})
            n += 1
    return n


def retrain_due(ledger: Ledger, as_of: pd.Timestamp) -> bool:
    """Monthly walk-forward retrain: due on the first run in a new calendar month (by data date, not wall clock)."""
    last = None
    for e in ledger.events("model_change"):
        if e["payload"].get("event") == "retrain":
            last = pd.Timestamp(e["payload"]["as_of"])
    return last is None or (as_of.year, as_of.month) != (last.year, last.month)
