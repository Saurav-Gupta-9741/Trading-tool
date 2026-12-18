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
from ce.learning.tuning import POOL_COLS, Recalibrator, Rules, in_regime, ranking_skill, resolved_before, tune
from ce.confidence.scoring import STACK_COLS, Stacker, logit, thresholds
from ce.data.clean import point_in_time_universe
from ce.features.relative import feature_cols, train_target
from ce.features.technical import FEATURES, build_features
from ce.labels.triple_barrier import label_panel
from ce.learning.decay import DecayState
from ce.models import ensemble as ens
from ce.models import lgbm
from ce.models.paths import path_check

log = logging.getLogger(__name__)
VOTING = ["paths", "lookalike", "llm_judge", "smart_money", "cross_market"]


OUTCOMES = ("label", "r_mult", "ret_net", "fwd_ret")


def drop_bad_windows(prices: pd.DataFrame, labs: pd.DataFrame, horizon: int, max_gap: float,
                     atr_window: int = 0, revert_days: int | None = None, revert_share: float | None = None,
                     min_volume_mult: float | None = None) -> pd.DataFrame:
    """Flag every trade whose 20-day window crosses a bad print: an overnight jump larger than ``max_gap`` (log) that
    no corporate action explains (prices arrive already adjusted for known splits/bonuses, so those jumps are gone)
    AND that looks like bad data rather than a real move. Outcomes are NOT blanked here; the result carries
    ``bad_window`` (bool) and ``bad_known`` (the first date on which that verdict could be known, NaT if not bad).

    A jump is a bad print if, within ``revert_days`` closes (gap day included), the price comes back at least
    ``revert_share`` of the way to the pre-gap close, or if neither the volume nor the traded value on the gap day or
    the day after reaches ``min_volume_mult`` x its 20-day median before the gap (no reaction; a missed split moves
    volume but not traded value, so both must rise). A jump that holds on heavy trading, e.g. a stock falling 40% on
    fraud news and staying down, is a real move and its trades are scored.

    The verdict looks a few days past the jump, i.e. past the decision date of the flagged rows. So it may only
    remove PAST rows from what a model learns (training and calibration rows whose ``bad_known`` is before the fold's
    test start); out-of-sample rows keep their raw outcomes and stay in the candidate set, as they would live.
    """
    revert_days = Settings.gap_revert_days if revert_days is None else revert_days
    revert_share = Settings.gap_revert_share if revert_share is None else revert_share
    min_volume_mult = Settings.gap_min_volume_mult if min_volume_mult is None else min_volume_mult
    has_vol = "volume" in prices
    cols = ["symbol", "date", "open", "close"] + (["volume"] if has_vol else [])
    p = prices[cols].sort_values(["symbol", "date"]).reset_index(drop=True)
    by = p.groupby("symbol")
    pc = by["close"].shift(1)
    jump = np.log(p["open"] / pc)
    big = (jump.abs() > max_gap).to_numpy()
    if has_vol:
        tv = p["close"] * p["volume"]
        base_v = by["volume"].transform(lambda v: v.rolling(20, min_periods=5).median().shift(1))
        base_tv = tv.groupby(p["symbol"]).transform(lambda v: v.rolling(20, min_periods=5).median().shift(1))
        # share-count-neutral reaction: the smaller of the volume and traded-value multiples on that day. The
        # traded-value test only matters for a jump the size of a split or bonus (a missed share-count change moves
        # volume but not value); after a far bigger fall value cannot rise, so there volume alone decides.
        from ce.data.clean import COMMON_RATIOS
        split_like = (np.abs(np.abs(jump.to_numpy())[:, None] - np.log(COMMON_RATIOS)[None, :]) < 0.05).any(1)
        # each multiple is read on the gap day or the next; the gap day's size decides which test applies to both
        vm = p["volume"] / base_v
        both = pd.Series(np.minimum(vm, tv / base_tv), index=p.index)
        vm2 = np.fmax(vm.to_numpy(), vm.groupby(p["symbol"]).shift(-1).to_numpy())
        both2 = np.fmax(both.to_numpy(), both.groupby(p["symbol"]).shift(-1).to_numpy())
        react = np.where(split_like, both2, vm2)
    sym = p["symbol"].to_numpy()
    close = p["close"].to_numpy(float)
    day = (p["date"].to_numpy("datetime64[D]").astype("int64")).astype(float)    # days since epoch
    gap = np.zeros(len(p), bool)
    known = np.full(len(p), np.inf)            # day on which a bad jump's verdict is final (last day it looks at)
    for j in np.flatnonzero(big):
        g, prev = jump.iat[j], pc.iat[j]
        k = j
        while k + 1 < len(p) and k + 1 < j + revert_days and sym[k + 1] == sym[j]:
            k += 1
        kept = np.log(close[j:k + 1] / prev) / g           # share of the jump still in the price, day by day
        reverted = bool((kept <= 1 - revert_share).any())
        quiet = not has_vol or not (react[j] >= min_volume_mult)     # no volume data / NaN baseline: unconfirmed
        gap[j] = reverted or quiet
        if gap[j]:
            last = k
            if has_vol and k == j and j + 1 < len(p) and sym[j + 1] == sym[j]:
                last = j + 1                                # the volume test also reads the next day
            known[j] = day[last]
    s_known = pd.Series(np.where(gap, known, np.inf))
    grp = p["symbol"]
    # a row's trade spans days t+1..t+horizon: look forward over that window (earliest verdict among its bad jumps)
    fwd = (s_known[::-1].groupby(grp[::-1]).rolling(horizon, min_periods=1).min()
           .reset_index(level=0, drop=True).sort_index())
    when = fwd.groupby(grp).shift(-1).fillna(np.inf).to_numpy()
    if atr_window:
        # a jump inside the ATR window behind a decision makes its stop and target the wrong size: skip those too
        back = s_known.groupby(grp).rolling(atr_window, min_periods=1).min().reset_index(level=0, drop=True)
        when = np.minimum(when, back.sort_index().fillna(np.inf).to_numpy())   # rolling turns inf into NaN
    idx = pd.MultiIndex.from_frame(p[["symbol", "date"]])
    when = pd.Series(when, index=idx).reindex(pd.MultiIndex.from_frame(labs[["symbol", "date"]])).to_numpy()
    bad = np.isfinite(when)
    out = labs.copy()
    out["bad_window"] = bad
    out["bad_known"] = pd.to_datetime(np.where(bad, when, np.nan), unit="D")
    return out


def build_panel(data: dict, s: Settings) -> pd.DataFrame:
    prices = data["prices"]
    feats = build_features(prices, data["index"], data.get("macro"), data.get("sectors"), data.get("meta"),
                           s.atr_window, event_features=getattr(s, "event_features", False),
                           results_calendar=data.get("results_calendar"),
                           event_window=getattr(s, "event_window", 20),
                           results_window=getattr(s, "results_window", 63))
    feats = add_shape(feats)
    labs = label_panel(prices, feats, s.horizon, s.target_atr, s.stop_atr, s.cost_round_trip,
                       lock_aware=s.label_lock_aware, lock_frac=getattr(s, "lock_range_frac", None))
    labs = drop_bad_windows(prices, labs, s.horizon, s.max_overnight_gap, s.atr_window, s.gap_revert_days,
                            s.gap_revert_share, s.gap_min_volume_mult)
    # `label` etc. are blanked over bad windows (what a model may learn from); the `*_raw` copies are what an
    # out-of-sample row is scored on, since the bad-print verdict looks a few days past the decision
    for c in OUTCOMES:
        if c in labs:
            labs[f"{c}_raw"] = labs[c]
            labs.loc[labs["bad_window"].to_numpy(bool), c] = np.nan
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


def _score_checks(part: pd.DataFrame, base: float, la: LookalikeIndex, pc: PathCache, s: Settings,
                  specialists: dict | None = None, margins: dict | None = None) -> tuple[pd.DataFrame, dict | None]:
    """Score every check and set its vote. Returns the scored block and the vote margins used (learned from this
    block's candidates when ``margins`` is None and ``s.learned_checks`` is on; None when the old fixed rules run)."""
    part = part.copy()
    part["s_primary"] = logit(part["p_primary"])
    for c in VOTING:
        part[f"s_{c}"] = 0.0
        part[f"v_{c}"] = 0.0
    part["p_paths"], part["la_win"] = np.nan, np.nan
    cand = part["candidate"].to_numpy(bool)
    sub = part[cand]
    if len(sub):
        pp = np.array([pc.prob(sy, d, a, base) for sy, d, a in zip(sub["symbol"], sub["date"], sub["atr"])])
        part.loc[sub.index, "p_paths"] = pp
        part.loc[sub.index, "s_paths"] = np.nan_to_num(pp - base)
        q = la.query(sub)
        part.loc[sub.index, "la_win"] = q["la_win"]
        part.loc[sub.index, "s_lookalike"] = np.nan_to_num(q["la_win"].to_numpy() - la.base)
    return ck.apply_votes(part, {"paths": base, "lookalike": la.base}, s, specialists, margins)


def measure_skill(past_all, cal, cal_prob, test_start, tdays, s: Settings):
    """Ranking skill from the most recent resolved out-of-sample candidates (look-back = tune_lookback_days);
    falls back to the fold's calibration block when that history is too thin."""
    if past_all is not None and len(past_all):
        p = past_all[past_all["candidate"].astype(bool)]
        p = p[p["date"] >= tdays[max(0, tdays.searchsorted(test_start) - s.tune_lookback_days)]]
        if len(p) >= s.skill_min_n:
            return ranking_skill(p["prob_raw"].to_numpy(float), p["label"].to_numpy(float), "past_oos", s.skill_min_n, s.skill_z,
                                 dates=p["date"].to_numpy(), block=s.horizon)
    m = cal["candidate"].to_numpy(bool) if "candidate" in cal else np.ones(len(cal), bool)
    return ranking_skill(np.asarray(cal_prob, float)[m], cal["label"].to_numpy(float)[m], "calibration", s.skill_min_n, s.skill_z,
                        dates=cal["date"].to_numpy()[m] if "date" in cal else None, block=s.horizon)


def run(data: dict, s: Settings, panel: pd.DataFrame | None = None, max_folds: int | None = None,
        test_from: pd.Timestamp | None = None) -> RunResult:
    t0 = time.time()
    df = panel if panel is not None else build_panel(data, s)
    h_start = holdout_start(df["date"], s.holdout_months)
    # out-of-sample rows are kept and scored on their raw outcomes: whether a window holds a bad print is judged
    # from prices after the decision, so it may only drop past (training / calibration) rows, per fold, below
    lab = df["label_raw"] if "label_raw" in df else df["label"]
    df = df[df["in_universe"] & lab.notna() & df["atr"].notna()].copy()
    for c in OUTCOMES:
        if f"{c}_raw" in df:
            df[c] = df.pop(f"{c}_raw")
    df = df[research_mask(df, h_start)].reset_index(drop=True)
    bad_known = (df["bad_known"].to_numpy("datetime64[ns]") if "bad_known" in df
                 else np.full(len(df), np.datetime64("NaT"), "datetime64[ns]"))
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
    history: list[pd.DataFrame] = []   # out-of-sample rows of earlier folds, for learning the signal rules
    X_cols = feature_cols(FEATURES, df, s)
    for f in folds:
        # past rows whose window crosses a bad print known as such before this fold's test block: not learned from
        train_idx = f.train_idx[~(bad_known[f.train_idx] < np.datetime64(f.test_start, "ns"))]
        train, test = df.loc[train_idx], df.loc[f.test_idx].copy()
        assert_no_holdout(train, h_start, f"fold {f.k} train")
        assert_no_holdout(test, h_start, f"fold {f.k} test")
        fit_idx, cal_idx = inner_split(df, train_idx, 12, s.embargo_days, tdays)
        fit, cal = df.loc[fit_idx], df.loc[cal_idx].copy()
        base = float(train["label"].mean())
        # primary model (one LightGBM, or the `ensemble` average): fitted on `fit` to score the cal block (where an
        # ensemble's per-member calibrators are learned), refit on all of `train` to score the test block
        m_a = ens.fit_primary(fit[X_cols], train_target(fit, s), s)
        ens.calibrate_primary(m_a, cal[X_cols], train_target(cal, s))
        cal["p_primary"] = ens.predict_primary(m_a, cal[X_cols])
        m_full = ens.share_calibration(ens.fit_primary(train[X_cols], train_target(train, s), s), m_a)
        test["p_primary"] = ens.predict_primary(m_full, test[X_cols])
        imp = ens.importance(m_full, X_cols)
        cal["candidate"] = _candidates(cal, s.candidates_per_day)
        test["candidate"] = _candidates(test, s.candidates_per_day)
        la_cal = LookalikeIndex().fit(fit, cal["date"].min())
        la_test = LookalikeIndex().fit(train, f.test_start)
        # learned specialists: the cal block is scored by ones fitted on `fit`, the test block by ones fitted on
        # all of `train` (same pattern as the primary model); vote margins are learned on cal and reused on test
        sp_cal = ck.fit_specialists(fit, s) if s.learned_checks else None
        sp_test = ck.fit_specialists(train, s) if s.learned_checks else None
        cal, margins = _score_checks(cal, base, la_cal, pc, s, sp_cal)
        test, _ = _score_checks(test, base, la_test, pc, s, sp_test, margins)

        # learning loop inside the backtest: judge each check on the previous fold's resolved test outcomes
        if not decay.backtest_rate:
            for c in VOTING:
                m = cal[f"v_{c}"] == 1
                if m.sum() >= 30:
                    decay.backtest_rate[c] = float(cal.loc[m, "label"].mean())
        if prev_test is not None:
            # only outcomes already resolved before this fold starts (no look-ahead into the last 20 days)
            prev_res = resolved_before(prev_test, f.test_start, tdays, s.horizon)
            for c in VOTING:
                m = prev_res[f"v_{c}"] == 1
                decay.evaluate(c, int(prev_res.loc[m, "label"].sum()), int(m.sum()), f.test_start.date())
        active = {c: (0.0 if c in decay.dropped else 1.0) for c in VOTING}
        active["llm_judge"] = active_llm * active["llm_judge"]
        n_active = int(sum(v > 0 for v in active.values()))

        st = Stacker(active).fit(cal)
        cal_prob = st.prob(cal)
        test["prob_raw"] = st.prob(test)
        test["prob"] = test["prob_raw"]
        # keep the odds honest: re-map them to the hit rates of past resolved signals (no look-ahead)
        past_all = resolved_before(pd.concat(history, ignore_index=True) if history else None, f.test_start, tdays, s.horizon)
        recal = Recalibrator(s.recalibrate_min_n)
        if past_all is not None and len(past_all):
            pc_ = past_all[past_all["candidate"].astype(bool)]
            recal.fit(pc_["prob_raw"].to_numpy(float), pc_["label"].to_numpy(float))
        test["prob"] = recal.transform(test["prob_raw"].to_numpy(float))
        thr_low, thr_high, be = thresholds(cal, cal_prob, s.target_precision)
        agree = sum((test[f"v_{c}"] == 1).astype(int) * (active[c] > 0) for c in VOTING)
        test["agree"], test["n_active"] = agree.to_numpy(), n_active
        rules = Rules(thr_high - be, s.high_frac, s.low_frac, "settings", 0)
        if s.tune_levels:
            past = resolved_before(pd.concat(history, ignore_index=True) if history else None, f.test_start, tdays, s.horizon)
            if past is not None and len(past):
                past = past[past["date"] >= tdays[max(0, tdays.searchsorted(f.test_start) - s.tune_lookback_days)]]
            if past is not None and len(past):
                past = past.assign(prob=recal.transform(past["prob_raw"].to_numpy(float)))
            pool = past
            if past is None or past["candidate"].sum() < 4 * s.tune_min_signals:
                cal_pool = cal.assign(prob=recal.transform(cal_prob), prob_raw=cal_prob, n_active=n_active,
                                      agree=sum((cal[f"v_{c}"] == 1).astype(int) * (active[c] > 0) for c in VOTING))[POOL_COLS]
                pool = pd.concat([x for x in (past, cal_pool) if x is not None and len(x)], ignore_index=True)
            rules = tune(pool, be, s)
            if s.target_precision is None:
                thr_high = be + rules.margin
        test["level"] = ck.signal_levels(test["prob"].to_numpy(), test["agree"].to_numpy(), n_active, thr_high,
                                         thr_low, rules.high_frac, rules.low_frac, test["candidate"].to_numpy(bool))
        test.loc[~in_regime(test, rules.regime) & test["level"].isin(["HIGH", "LOW"]), "level"] = "NO TRADE"
        skill = None
        if s.skill_gate:
            skill = measure_skill(past_all, cal, cal_prob, f.test_start, tdays, s)
            if not skill.ok:
                test.loc[test["level"].isin(["HIGH", "LOW"]), "level"] = "NO TRADE"
        pr = PriceRange(0.8).fit(fit[X_cols], fit["fwd_ret"], cal[X_cols], cal["fwd_ret"], s.seed, ens.make_regressor(s))
        mid, lo, hi = pr.interval(test[X_cols])
        test["fwd_mid"], test["fwd_lo"], test["fwd_hi"] = mid, lo, hi
        if s.rank_model:  # ranker on the forward return net of the day's universe mean (market-neutral ranking)
            rel = train["fwd_ret"] - train.groupby("date")["fwd_ret"].transform("mean")
            ok = rel.notna().to_numpy()
            rk = ens.make_regressor(s)
            rk = lgbm.fit_regressor(train.loc[ok, X_cols], rel[ok], s.seed) if rk is None else rk.fit(train.loc[ok, X_cols], rel[ok])
            test["rank_score"] = rk.predict(test[X_cols])
        if s.ev_filter:  # cost-aware: a HIGH needs a predicted forward return above the round-trip cost
            test.loc[(test["level"] == "HIGH") & ~(test["fwd_mid"] > s.cost_round_trip), "level"] = "NO TRADE"
        test["fold"] = f.k
        out.append(test)
        history.append(test[POOL_COLS])
        prev_test = test
        finfo.append({"fold": f.k, "test_start": str(f.test_start.date()), "test_end": str(f.test_end.date()),
                      "n_train": len(train), "n_test": len(test), "base_rate": base, "thr_low": thr_low,
                      "thr_high": thr_high, "breakeven": be, "n_active": n_active,
                      "dropped": sorted(decay.dropped), "weights": st.weights(),
                      "vote_margins": None if margins is None else {k: (None if not np.isfinite(v) else round(v, 5))
                                                                    for k, v in margins.items()},
                      "specialists": None if sp_test is None else {k: v.coefs() for k, v in sp_test.items()},
                      "vote_share": {c: round(float((test.loc[test["candidate"], f"v_{c}"] != 0).mean()), 3)
                                     for c in VOTING} if test["candidate"].any() else None, "rules": rules.as_dict(), "recalibrated": recal.cal is not None,
                      "skill": None if skill is None else skill.as_dict(),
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
