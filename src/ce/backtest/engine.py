"""The walk-forward research engine: data -> features -> labels -> folds -> model + checks -> calibrated signals.

Everything a fold sees is from before its test block (purged and embargoed); the locked holdout is never loaded
into research. The cascade runs expensive checks only on the top-K candidates per day.
"""
from __future__ import annotations

import logging
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ce.backtest.walkforward import (assert_no_holdout, holdout_start, inner_split, research_mask, walk_forward)
from ce.config import Settings
from ce.confidence import checks as ck
from ce.confidence.conformal import PriceRange
from ce.confidence.lookalike import LookalikeIndex, add_shape, emb_cols
from ce.confidence.scoring import STACK_COLS, Stacker, logit, thresholds
from ce.data.clean import point_in_time_universe
from ce.features.technical import FEATURES, build_features
from ce.labels.triple_barrier import label_panel
from ce.learning.decay import DecayState
from ce.models import lgbm
from ce.models.paths import path_check

log = logging.getLogger(__name__)
VOTING = ["paths", "lookalike", "llm_judge", "smart_money", "cross_market"]


def build_panel(data: dict, s: Settings) -> pd.DataFrame:
    prices = data["prices"]
    feats = build_features(prices, data["index"], data.get("macro"), data.get("sectors"), data.get("meta"),
                           s.atr_window)
    feats = add_shape(feats)
    labs = label_panel(prices, feats, s.horizon, s.target_atr, s.stop_atr, s.cost_round_trip)
    uni = point_in_time_universe(prices, s.universe_size, s.liquidity_window, s.min_history)
    df = feats.merge(labs, on=["symbol", "date"], how="left").merge(uni, on=["symbol", "date"], how="left")
    df["in_universe"] = df["in_universe"].fillna(False).astype(bool)
    return df


@dataclass
class RunResult:
    oos: pd.DataFrame
    folds: list = field(default_factory=list)
    decay_history: list = field(default_factory=list)
    holdout_start: pd.Timestamp | None = None
    efficiency: dict = field(default_factory=dict)
    importance: pd.Series | None = None
    settings: dict = field(default_factory=dict)


class PathCache:
    def __init__(self, prices: pd.DataFrame, s: Settings):
        self.s = s
        self.arr = {}
        for sym, g in prices.sort_values("date").groupby("symbol", sort=False):
            self.arr[sym] = (pd.DatetimeIndex(g["date"]), *(g[k].to_numpy(float) for k in ("open", "high", "low", "close")))
        self.cache: dict = {}
        self.paths_drawn = 0

    def prob(self, sym, date, atr_t, decision) -> float:
        key = (sym, date)
        if key in self.cache:
            return self.cache[key]
        d, o, h, l, c = self.arr[sym]
        i = d.searchsorted(date, side="right")  # bars up to and including the decision date
        rng = np.random.default_rng(zlib.crc32(f"{sym}|{date}".encode()))
        p, n = path_check(o[:i], h[:i], l[:i], c[:i], atr_t, self.s.horizon, self.s.target_atr, self.s.stop_atr,
                          decision, rng, self.s.paths_initial, self.s.paths_max)
        self.paths_drawn += n
        self.cache[key] = p
        return p


def _candidates(df: pd.DataFrame, k: int) -> np.ndarray:
    r = df.groupby("date")["p_primary"].rank(ascending=False, method="first")
    return (r <= k).to_numpy()


def _score_checks(part: pd.DataFrame, base: float, la: LookalikeIndex, pc: PathCache, s: Settings) -> pd.DataFrame:
    part = part.copy()
    part["s_primary"] = logit(part["p_primary"])
    for c in VOTING:
        part[f"s_{c}"] = 0.0
        part[f"v_{c}"] = 0.0
    cand = part["candidate"].to_numpy(bool)
    sub = part[cand]
    if len(sub):
        pp = np.array([pc.prob(sy, d, a, base) for sy, d, a in zip(sub["symbol"], sub["date"], sub["atr"])])
        part.loc[sub.index, "p_paths"] = pp
        part.loc[sub.index, "s_paths"] = np.nan_to_num(pp - base)
        part.loc[sub.index, "v_paths"] = ck.vote_from_prob(pp, base)
        q = la.query(sub)
        part.loc[sub.index, "la_win"] = q["la_win"]
        part.loc[sub.index, "s_lookalike"] = np.nan_to_num(q["la_win"].to_numpy() - la.base)
        part.loc[sub.index, "v_lookalike"] = ck.vote_from_prob(q["la_win"].to_numpy(), la.base)
    sm_s, sm_v = ck.smart_money(part)
    cm_s, cm_v = ck.cross_market(part)
    part["s_smart_money"], part["v_smart_money"] = sm_s, sm_v
    part["s_cross_market"], part["v_cross_market"] = cm_s, cm_v
    return part


def run(data: dict, s: Settings, panel: pd.DataFrame | None = None, max_folds: int | None = None,
        test_from: pd.Timestamp | None = None) -> RunResult:
    t0 = time.time()
    df = panel if panel is not None else build_panel(data, s)
    h_start = holdout_start(df["date"], s.holdout_months)
    df = df[df["in_universe"] & df["label"].notna() & df["atr"].notna()].copy()
    df = df[research_mask(df, h_start)].reset_index(drop=True)
    assert_no_holdout(df, h_start, "after research filter")
    tdays = pd.DatetimeIndex(sorted(data["prices"]["date"].unique()))
    tdays = tdays[tdays < h_start]
    folds = walk_forward(df, s.train_years_min, s.test_months, s.embargo_days, tdays)
    if test_from is not None:
        folds = [f for f in folds if f.test_start >= test_from]
    if max_folds:
        folds = folds[:max_folds]
    pc = PathCache(data["prices"][data["prices"]["date"] < h_start], s)
    decay = DecayState()
    active_llm = 1.0 if s.use_llm else 0.0
    out, finfo, imp = [], [], None
    prev_test: pd.DataFrame | None = None
    X_cols = [c for c in FEATURES if c in df.columns]
    for f in folds:
        train, test = df.loc[f.train_idx], df.loc[f.test_idx].copy()
        assert_no_holdout(train, h_start, f"fold {f.k} train")
        assert_no_holdout(test, h_start, f"fold {f.k} test")
        fit_idx, cal_idx = inner_split(df, f.train_idx, 12, s.embargo_days, tdays)
        fit, cal = df.loc[fit_idx], df.loc[cal_idx].copy()
        base = float(train["label"].mean())
        m_a = lgbm.fit(fit[X_cols], fit["label"].astype(int), s.seed)
        cal["p_primary"] = lgbm.predict(m_a, cal[X_cols])
        m_full = lgbm.fit(train[X_cols], train["label"].astype(int), s.seed)
        test["p_primary"] = lgbm.predict(m_full, test[X_cols])
        imp = lgbm.importance(m_full, X_cols)
        cal["candidate"] = _candidates(cal, s.candidates_per_day)
        test["candidate"] = _candidates(test, s.candidates_per_day)
        la_cal = LookalikeIndex().fit(fit, cal["date"].min())
        la_test = LookalikeIndex().fit(train, f.test_start)
        cal = _score_checks(cal, base, la_cal, pc, s)
        test = _score_checks(test, base, la_test, pc, s)

        # learning loop inside the backtest: judge each check on the previous fold's resolved test outcomes
        if not decay.backtest_rate:
            for c in VOTING:
                m = cal[f"v_{c}"] == 1
                if m.sum() >= 30:
                    decay.backtest_rate[c] = float(cal.loc[m, "label"].mean())
        if prev_test is not None:
            for c in VOTING:
                m = prev_test[f"v_{c}"] == 1
                decay.evaluate(c, int(prev_test.loc[m, "label"].sum()), int(m.sum()), f.test_start.date())
        active = {c: (0.0 if c in decay.dropped else 1.0) for c in VOTING}
        active["llm_judge"] = active_llm * active["llm_judge"]
        n_active = int(sum(v > 0 for v in active.values()))

        st = Stacker(active).fit(cal)
        cal_prob = st.prob(cal)
        test["prob"] = st.prob(test)
        thr_low, thr_high, be = thresholds(cal, cal_prob, s.target_precision)
        agree = sum((test[f"v_{c}"] == 1).astype(int) * (active[c] > 0) for c in VOTING)
        test["agree"], test["n_active"] = agree.to_numpy(), n_active
        test["level"] = ck.signal_levels(test["prob"].to_numpy(), test["agree"].to_numpy(), n_active, thr_high,
                                         thr_low, s.high_frac, s.low_frac, test["candidate"].to_numpy(bool))
        pr = PriceRange(0.8).fit(fit[X_cols], fit["fwd_ret"], cal[X_cols], cal["fwd_ret"], s.seed)
        mid, lo, hi = pr.interval(test[X_cols])
        test["fwd_mid"], test["fwd_lo"], test["fwd_hi"] = mid, lo, hi
        test["fold"] = f.k
        out.append(test)
        prev_test = test
        finfo.append({"fold": f.k, "test_start": str(f.test_start.date()), "test_end": str(f.test_end.date()),
                      "n_train": len(train), "n_test": len(test), "base_rate": base, "thr_low": thr_low,
                      "thr_high": thr_high, "breakeven": be, "n_active": n_active,
                      "dropped": sorted(decay.dropped), "weights": st.weights(),
                      "n_high": int((test["level"] == "HIGH").sum()), "n_low": int((test["level"] == "LOW").sum()),
                      "hit_high": float(test.loc[test["level"] == "HIGH", "label"].mean()) if (test["level"] == "HIGH").any() else None})
        log.info("fold %s %s..%s high=%s", f.k, f.test_start.date(), f.test_end.date(), finfo[-1]["n_high"])
    oos = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    n_rows = len(oos)
    n_cand = int(oos["candidate"].sum()) if n_rows else 0
    eff = {"stock_days": n_rows, "candidates": n_cand, "candidate_share": n_cand / max(n_rows, 1),
           "paths_drawn": pc.paths_drawn, "paths_if_full_1000": 1000 * n_rows,
           "path_saving": 1 - pc.paths_drawn / max(1000 * n_rows, 1), "runtime_s": round(time.time() - t0, 1),
           "llm_calls_if_all": 20 * n_rows, "llm_calls_cascade_adaptive_est": int(n_cand * 0.2 * 6)}
    return RunResult(oos, finfo, decay.history, h_start, eff, imp, s.as_dict())
