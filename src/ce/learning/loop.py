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
    p = s.model_dir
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
                results_calendar: pd.DataFrame | None = None, extra: dict | None = None) -> pd.DataFrame:
    """``extra``: fields added to every card before it is logged (e.g. a data-hole flag)."""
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
                "disclaimer": DISCLAIMER, **(extra or {})}
        if log_it:
            card["ledger_hash"] = ledger.record_prediction(card)
        cards.append(card)
    return pd.DataFrame(cards)


def window_gap(dates, min_missing: int = 3) -> int:
    """Largest run of weekdays with no prices inside a run of trading dates (0 if none reaches ``min_missing``). A
    hole in the data (missing daily files) makes a 20-bar window cover more than 20 sessions and moves the entry."""
    d = pd.DatetimeIndex(dates)
    worst = 0
    for a, b in zip(d[:-1], d[1:]):
        m = len(pd.bdate_range(a, b)) - 2
        worst = max(worst, m)
    return worst if worst >= min_missing else 0


def resolve(ledger: Ledger, prices: pd.DataFrame, s: Settings) -> int:
    """Append an outcome for every open prediction whose 20-day window is now complete. A stock that stopped trading
    while the market went on for a full horizon is closed at its last bar (as in the backtest labels). Each outcome
    also says whether the next open was inside the card's entry zone and whether the window spans a hole in the data;
    the paper scoreboard keeps trades across a hole apart."""
    n = 0
    cal = pd.DatetimeIndex(sorted(prices["date"].unique()))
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
        ended = False
        if t + s.horizon >= len(g):
            after_last = len(cal) - 1 - int(cal.searchsorted(g["date"].iloc[-1]))
            # same test as the backtest labels (label_panel): ended once the market has traded MORE than a horizon past it
            if t + 1 >= len(g) or after_last <= s.horizon:
                continue
            ended = True        # stopped trading: close at its last bar, like the backtest labels
        win = g.iloc[t: t + s.horizon + 1].reset_index(drop=True)
        # with circuit locks an exit on a locked day waits for the next unlocked open, which can lie past the window
        lwin = g.iloc[t:].reset_index(drop=True) if lock is not None else win
        atr = pd.Series(np.r_[p["atr"], np.full(len(lwin) - 1, np.nan)])
        lab = triple_barrier(lwin, atr, s.horizon, s.target_atr, s.stop_atr, s.cost_round_trip, ended=ended,
                             lock_frac=lock).iloc[0]
        if not np.isfinite(lab["label"]):
            continue
        ez = p.get("entry_zone") or [np.nan, np.nan]
        o1 = float(win["open"].iloc[1])
        ledger.record_outcome(e["hash"], {"label": int(lab["label"]), "ret_net": float(lab["ret_net"]),
                                          "r_mult": float(lab["r_mult"]), "exit_date": str(pd.Timestamp(lab["exit_date"]).date()),
                                          "level": p["level"], "entry_open": o1,
                                          "entry_in_zone": bool(ez[0] <= o1 <= ez[1]),
                                          "data_gap_weekdays": window_gap(win["date"]), "stock_ended": ended})
        n += 1
    return n


def outcomes_frame(ledger: Ledger) -> pd.DataFrame:
    preds = {e["hash"]: e["payload"] for e in ledger.events("prediction")}
    rows = []
    for e in ledger.events("outcome"):
        p = preds.get(e["payload"]["prediction"])
        if p:
            rows.append({**{k: p[k] for k in ("symbol", "decision_date", "level", "odds")},
                         **{k: p[k] for k in ("checks_agree", "checks_active", "odds_raw", "vix_pct", "idx_above_ma200",
                                              "data_gap_recent") if k in p},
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


# --- ranked top-n list (the live twin of backtest/ranked.py) and the paper-trade scoreboard -------------------------

def rank_day(panel: pd.DataFrame, lm: LiveModel, s: Settings, as_of: pd.Timestamp | None = None) -> dict | None:
    """Today's ranked top-n, scored the way the backtest's ranked portfolio is: the live model's expected 20-day move
    (``fwd_mid``), blended with 12-1 momentum by the average of the two within-day percentile ranks when
    ``s.rank_blend`` names a column. Uses only rows of ``as_of`` (all known at that close). Returns a ledger payload."""
    as_of = as_of or panel["date"].max()
    today = panel[(panel["date"] == as_of) & panel["in_universe"] & panel["atr"].notna()].copy()
    if today.empty:
        return None
    mid, _, _ = lm.price_range.interval(today[lm.cols])
    today["fwd_mid"] = np.asarray(mid, float)
    blend = str(getattr(s, "rank_blend", "") or "")
    score = today["fwd_mid"].rank(pct=True)
    if blend and blend in today:
        score = (score + today[blend].rank(pct=True)) / 2
        score[today[blend].isna()] = np.nan
    else:
        blend = ""
    today["rank_score"] = score
    top = today.dropna(subset=["rank_score"]).sort_values(["rank_score", "symbol"], ascending=[False, True],
                                                          kind="mergesort").head(int(s.rank_n))
    rows = [{"rank": i + 1, "symbol": r["symbol"], "close": round(float(r["close"]), 2),
             "score": round(float(r["rank_score"]), 4), "exp_move_20d": round(float(np.expm1(r["fwd_mid"])), 4),
             "mom_12_1": None if not np.isfinite(r.get("mom_12_1", np.nan)) else round(float(np.expm1(r["mom_12_1"])), 4)}
            for i, (_, r) in enumerate(top.iterrows())]
    return {"decision_date": str(as_of.date()), "market": s.market, "n": int(s.rank_n), "hold_days": int(s.rank_every),
            "blend": blend or "none", "score": "fwd_mid", "cost_round_trip": s.cost_round_trip,
            "entry": "next session's open, equal weight", "top": rows,
            "universe": sorted(today["symbol"].astype(str).tolist()),
            "model_trained_until": lm.trained_on_until, "disclaimer": DISCLAIMER}


def _open_exit_returns(prices: pd.DataFrame, symbols: list, d: pd.Timestamp, hold: int, cost: float):
    """Net return from the open after ``d`` to the open ``hold`` sessions later, per symbol, on the market's own
    trading calendar. None if that exit open is not in the data yet. A stock that stops trading is marked at its
    last close before the exit. A stock with no entry open is left out."""
    cal = pd.DatetimeIndex(sorted(prices["date"].unique()))
    t = int(cal.searchsorted(d))
    if t >= len(cal) or cal[t] != d or t + 1 + hold >= len(cal):
        return None
    e_day, x_day = cal[t + 1], cal[t + 1 + hold]
    px = prices[prices["symbol"].isin(symbols) & (prices["date"] >= e_day) & (prices["date"] <= x_day)]
    out = {}
    for sy, g in px.sort_values("date").groupby("symbol"):
        first = g.iloc[0]
        if first["date"] != e_day or not np.isfinite(first["open"]) or first["open"] <= 0:
            continue
        last = g.iloc[-1]
        ex = float(last["open"]) if last["date"] == x_day and np.isfinite(last["open"]) else float(last["close"])
        out[sy] = ex * (1 - cost / 2) / (float(first["open"]) * (1 + cost / 2)) - 1
    return out, x_day


def _index_return(index: pd.DataFrame | None, d: pd.Timestamp, x_day: pd.Timestamp) -> float | None:
    """The benchmark's return over a ranked list's holding window, no costs: from the next open after ``d`` (or the
    close of ``d`` when the index has no opens) to the open of ``x_day`` (or the last close before it)."""
    if index is None or not len(index) or "close" not in index:
        return None
    ix = index.assign(date=pd.to_datetime(index["date"])).sort_values("date")
    has_open = "open" in ix and ix["open"].notna().any()
    after = ix[ix["date"] > d]
    if has_open and len(after) and np.isfinite(after.iloc[0]["open"]):
        a = float(after.iloc[0]["open"])
    else:
        before = ix[ix["date"] <= d]
        a = float(before.iloc[-1]["close"]) if len(before) and before.iloc[-1]["date"] == d else np.nan
    at_x = ix[ix["date"] == x_day]
    if has_open and len(at_x) and np.isfinite(at_x.iloc[0]["open"]):
        b = float(at_x.iloc[0]["open"])
    else:
        prev = ix[ix["date"] < x_day]
        b = float(prev.iloc[-1]["close"]) if len(prev) else np.nan
    return float(b / a - 1) if np.isfinite(a) and np.isfinite(b) and a > 0 else None


def resolve_rankings(ledger: Ledger, prices: pd.DataFrame, s: Settings, index: pd.DataFrame | None = None) -> int:
    """Append a ranking_outcome for every logged ranking whose holding window has ended in the data: the top-n's
    average return after costs (bought at the next open, sold at the open ``hold_days`` sessions later) against the
    equal-weight basket of that day's whole universe (same entry and exit, no costs) and, when ``index`` (the market's
    benchmark, date/close and optionally open) is given, against the index over the same window (no costs)."""
    done = {e["payload"]["ranking"] for e in ledger.events("ranking_outcome")}
    n = 0
    for e in ledger.events("ranking"):
        if e["hash"] in done:
            continue
        p = e["payload"]
        d, hold = pd.Timestamp(p["decision_date"]), int(p.get("hold_days", s.rank_every))
        top = [r["symbol"] for r in p["top"]]
        res = _open_exit_returns(prices, top, d, hold, float(p.get("cost_round_trip", s.cost_round_trip)))
        if res is None:
            continue
        r_top, x_day = res
        r_all, _ = _open_exit_returns(prices, p.get("universe", top), d, hold, 0.0)
        top_ret = float(np.mean(list(r_top.values()))) if r_top else None
        bas_ret = float(np.mean(list(r_all.values()))) if r_all else None
        cal = pd.DatetimeIndex(sorted(prices["date"].unique()))
        ledger.append("ranking_outcome", {
            "ranking": e["hash"], "decision_date": p["decision_date"], "exit_date": str(x_day.date()),
            "data_gap_weekdays": window_gap(cal[(cal >= d) & (cal <= x_day)]),
            "top_ret_net": top_ret, "basket_ret": bas_ret,
            "excess": None if top_ret is None or bas_ret is None else top_ret - bas_ret,
            "index_ret": _index_return(index, d, x_day),
            "per_symbol": {k: round(v, 5) for k, v in r_top.items()}, "n_basket": len(r_all)})
        n += 1
    return n


def _due(day: str, sessions: int) -> str:
    """Rough first date a window can close (weekdays only; exchange holidays push it out a little)."""
    return str((pd.Timestamp(day) + pd.offsets.BDay(sessions)).date())


def paper_scoreboard(ledger: Ledger, s: Settings) -> dict:
    """Running paper-trade record from the ledger alone. HIGH and LOW cards are the paper trades (entry at the next
    open, stop 1 ATR, target 2 ATR, 20 sessions, costs included); NO TRADE cards are resolved too, as a yardstick."""
    preds = [e["payload"] for e in ledger.events("prediction")]
    df = outcomes_frame(ledger)
    done = set(zip(df["symbol"], df["decision_date"])) if len(df) else set()
    gap = pd.Series(False, index=df.index)
    for c in ("data_gap_weekdays", "data_gap_recent"):   # outcome window, or the decision day's own features
        if c in df:
            gap |= df[c].fillna(0).astype(float) > 0
    out = {"predictions": len(preds), "resolved": int(len(df)), "levels": {}, "cost_round_trip": s.cost_round_trip,
           "left_out_for_data_holes": int(gap.sum()),
           "opened_outside_zone": int((df["entry_in_zone"] == False).sum()) if "entry_in_zone" in df else 0}  # noqa: E712
    df = df[~gap.to_numpy(bool)]
    for lv in ("HIGH", "LOW", "NO TRADE"):
        logged = [p for p in preds if p.get("level") == lv]
        open_ = [p for p in logged if (p["symbol"], p["decision_date"]) not in done]
        g = df[df["level"] == lv] if len(df) else df
        out["levels"][lv] = {
            "logged": len(logged), "open": len(open_), "resolved": int(len(g)),
            "hit_rate": float(g["label"].mean()) if len(g) else None,
            "avg_R": float(g["r_mult"].mean()) if len(g) else None,
            "avg_ret_net": float(g["ret_net"].mean()) if len(g) else None,
            "first_due": min((_due(p["decision_date"], s.horizon) for p in open_), default=None)}
    trades = df[df["level"].isin(["HIGH", "LOW"])] if len(df) else df
    out["trades"] = {"resolved": int(len(trades)),
                     "hit_rate": float(trades["label"].mean()) if len(trades) else None,
                     "avg_R": float(trades["r_mult"].mean()) if len(trades) else None,
                     "avg_ret_net": float(trades["ret_net"].mean()) if len(trades) else None,
                     "open": sum(out["levels"][lv]["open"] for lv in ("HIGH", "LOW"))}
    rk = [e for e in ledger.events("ranking")]
    ro_all = [e["payload"] for e in ledger.events("ranking_outcome")]
    done_r = {o["ranking"] for o in ro_all}
    ro = [o for o in ro_all if not o.get("data_gap_weekdays")]
    ex = [o["excess"] for o in ro if o.get("excess") is not None]
    out["ranked"] = {"logged": len(rk), "resolved": len(ro), "left_out_for_data_holes": len(ro_all) - len(ro),
                     "avg_top_ret_net": float(np.mean([o["top_ret_net"] for o in ro if o.get("top_ret_net") is not None])) if ro else None,
                     "avg_basket_ret": float(np.mean([o["basket_ret"] for o in ro if o.get("basket_ret") is not None])) if ro else None,
                     "avg_excess": float(np.mean(ex)) if ex else None,
                     "beat_basket": float(np.mean([x > 0 for x in ex])) if ex else None,
                     "first_due": min((_due(e["payload"]["decision_date"], int(e["payload"].get("hold_days", s.rank_every)) + 1)
                                       for e in rk if e["hash"] not in done_r), default=None)}
    n = out["trades"]["resolved"]
    out["note"] = ("No paper trade has finished its 20-session window yet." if n == 0 else
                   f"Only {n} paper trades have finished: far too few to judge the tool (it takes a few hundred)."
                   if n < 100 else f"{n} paper trades finished.")
    return out


LIVE_MIN_CLOSED = 30   # below this many closed live picks the page says plainly that it is too early to judge


def live_record(ledger: Ledger, s: Settings) -> dict:
    """The live forward record of the ranked top-n lists, from the ledger's ``ranking`` and ``ranking_outcome``
    events only (never the backtest). A pick is one stock in one logged list. Lists whose window spans a hole in the
    price data are counted but left out of the averages, as in ``paper_scoreboard``.

    since: first logged list's decision date; picks_logged / picks_closed / picks_open; hit_rate: share of closed
    picks with a positive return after costs; avg_ret_net: their average return after costs; lists_*: the same per
    list; avg_top_ret_net / avg_index_ret / avg_basket_ret: average per closed list (20-session windows; daily lists
    overlap, so they are not independent); beat_index: share of closed lists whose top n beat the index;
    too_early: fewer than ``LIVE_MIN_CLOSED`` closed picks."""
    rk = list(ledger.events("ranking"))
    outs = {e["payload"]["ranking"]: e["payload"] for e in ledger.events("ranking_outcome")}
    closed = [o for h, o in outs.items() if any(e["hash"] == h for e in rk)]
    usable = [o for o in closed if not o.get("data_gap_weekdays")]
    rets = [float(v) for o in usable for v in (o.get("per_symbol") or {}).values() if v is not None and np.isfinite(v)]
    mean = lambda xs: float(np.mean(xs)) if xs else None  # noqa: E731
    tops = [o["top_ret_net"] for o in usable if o.get("top_ret_net") is not None]
    idx_pairs = [(o["top_ret_net"], o["index_ret"]) for o in usable
                 if o.get("top_ret_net") is not None and o.get("index_ret") is not None]
    open_rk = [e for e in rk if e["hash"] not in outs]
    picks_logged = sum(len(e["payload"].get("top") or []) for e in rk)
    picks_closed = sum(len(o.get("per_symbol") or {}) for o in closed)
    return {
        "since": min((str(e["payload"].get("decision_date"))[:10] for e in rk), default=None),
        "last": max((str(e["payload"].get("decision_date"))[:10] for e in rk), default=None),
        "lists_logged": len(rk), "lists_closed": len(closed), "lists_open": len(open_rk),
        "picks_logged": picks_logged, "picks_closed": picks_closed,
        "picks_open": sum(len(e["payload"].get("top") or []) for e in open_rk),
        "picks_scored": len(rets), "left_out_for_data_holes": len(closed) - len(usable),
        "hit_rate": mean([r > 0 for r in rets]), "avg_ret_net": mean(rets),
        "avg_top_ret_net": mean(tops), "avg_basket_ret": mean([o["basket_ret"] for o in usable
                                                              if o.get("basket_ret") is not None]),
        "avg_index_ret": mean([b for _, b in idx_pairs]), "avg_top_ret_vs_index": mean([a for a, _ in idx_pairs]),
        "lists_vs_index": len(idx_pairs), "beat_index": mean([a > b for a, b in idx_pairs]),
        "hold_days": int((rk[-1]["payload"].get("hold_days") if rk else None) or s.rank_every),
        "first_due": min((_due(e["payload"]["decision_date"], int(e["payload"].get("hold_days", s.rank_every)) + 1)
                          for e in open_rk), default=None),
        "too_early": len(rets) < LIVE_MIN_CLOSED, "min_closed": LIVE_MIN_CLOSED,
    }
