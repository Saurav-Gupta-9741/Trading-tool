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

from ce.backtest.walkforward import (assert_no_holdout, effective_embargo, holdout_start, inner_split, research_mask,
                                    walk_forward)
from ce.config import Settings
from ce.confidence import checks as ck
from ce.confidence.conformal import PriceRange
from ce.confidence.lookalike import LookalikeIndex, add_shape, emb_cols
from ce.learning.tuning import POOL_COLS, Recalibrator, Rules, in_regime, ranking_skill, resolved_before, tune
from ce.confidence.scoring import STACK_COLS, Stacker, logit, thresholds
from ce.data.clean import point_in_time_universe
from ce.features.relative import breadth_opts, feature_cols, fit_primary, is_regression, sector_opts, train_target
from ce.features.technical import FEATURES, build_features
from ce.features.xsrank import StockBlocks
from ce.labels.triple_barrier import label_panel
from ce.learning.decay import DecayState
from ce.models import ensemble as ens
from ce.models import lgbm
from ce.models.paths import path_prob, relative_bars

log = logging.getLogger(__name__)
VOTING = ["paths", "lookalike", "llm_judge", "smart_money", "cross_market"]
# out-of-sample history kept between folds: the tuning pool plus each row's own outcome end, so resolved_before can
# tell when a stock with missing bars really finished its window
HISTORY_COLS = POOL_COLS + ["label_end"]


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
    b = StockBlocks(p["symbol"])        # per-stock shifts and windows over the sorted rows, all stocks at once
    pc = pd.Series(b.shift(p["close"], 1))
    jump = np.log(p["open"] / pc)
    big = (jump.abs() > max_gap).to_numpy()
    if has_vol:
        tv = p["close"] * p["volume"]
        base_v = b.shift(b.rolling(p["volume"], 20, 5).median().to_numpy(), 1)
        base_tv = b.shift(b.rolling(tv, 20, 5).median().to_numpy(), 1)
        # share-count-neutral reaction: the smaller of the volume and traded-value multiples on that day. The
        # traded-value test only matters for a jump the size of a split or bonus (a missed share-count change moves
        # volume but not value); after a far bigger fall value cannot rise, so there volume alone decides.
        from ce.data.clean import COMMON_RATIOS
        split_like = (np.abs(np.abs(jump.to_numpy())[:, None] - np.log(COMMON_RATIOS)[None, :]) < 0.05).any(1)
        # each multiple is read on the gap day or the next; the gap day's size decides which test applies to both
        vm = p["volume"].to_numpy(float) / base_v
        both = np.minimum(vm, tv.to_numpy(float) / base_tv)
        vm2 = np.fmax(vm, b.shift(vm, -1))
        both2 = np.fmax(both, b.shift(both, -1))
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
    s_known = np.where(gap, known, np.inf)
    # a row's trade spans days t+1..t+horizon: look forward over that window (earliest verdict among its bad jumps).
    # Rolling windows read inf as missing (NaN), hence the fillna(inf) after each.
    rb = StockBlocks(sym[::-1])
    fwd = rb.rolling(s_known[::-1], horizon, 1).min().to_numpy()[::-1]
    when = b.shift(fwd, -1)
    when = np.where(np.isnan(when), np.inf, when)
    if atr_window:
        # a jump inside the ATR window behind a decision makes its stop and target the wrong size: skip those too
        back = b.rolling(s_known, atr_window, 1).min().to_numpy()
        when = np.minimum(when, np.where(np.isnan(back), np.inf, back))
    idx = pd.MultiIndex.from_frame(p[["symbol", "date"]])
    when = pd.Series(when, index=idx).reindex(pd.MultiIndex.from_frame(labs[["symbol", "date"]])).to_numpy()
    bad = np.isfinite(when)
    out = labs.copy(deep=False)     # copy-on-write: the caller's frame is left as it was
    out["bad_window"] = bad
    out["bad_known"] = pd.to_datetime(np.where(bad, when, np.nan), unit="D")
    return out


def _left_join(left: pd.DataFrame, right: pd.DataFrame, on: list[str]) -> pd.DataFrame:
    """``left.merge(right, on=on, how="left")`` without copying ``left``'s columns: when every left row finds
    exactly one right row (as for the panel's feature, label and universe frames, one row per stock-day each) the
    right columns are taken into place and set beside the left ones; anything else goes to ``merge``."""
    extra = [c for c in right.columns if c not in on]
    if (any(c in left.columns for c in extra) or any(left[k].dtype != right[k].dtype for k in on)
            or not len(left) or not len(right)):
        return left.merge(right, on=on, how="left")
    ri = pd.MultiIndex.from_frame(right[on])
    if not ri.is_unique:
        return left.merge(right, on=on, how="left")
    pos = ri.get_indexer(pd.MultiIndex.from_frame(left[on]))
    if (pos < 0).any():
        return left.merge(right, on=on, how="left")
    taken = right[extra].take(pos).reset_index(drop=True)
    return pd.concat([left.reset_index(drop=True), taken], axis=1)


def build_panel(data: dict, s: Settings, universe_only: bool = False) -> pd.DataFrame:
    """Features, labels and universe flag for every stock-day. ``universe_only``: return only the rows inside the
    point-in-time universe (all a backtest uses); every feature is still computed on all rows first, so the kept
    rows hold exactly the values the full panel has, but labels are worked out only for them and memory stays low."""
    prices = data["prices"]
    feats = build_features(prices, data["index"], data.get("macro"), data.get("sectors"), data.get("meta"),
                           s.atr_window, event_features=getattr(s, "event_features", False),
                           results_calendar=data.get("results_calendar"),
                           event_window=getattr(s, "event_window", 20),
                           results_window=getattr(s, "results_window", 63),
                           sector_features=getattr(s, "sector_features", False),
                           breadth_features=getattr(s, "breadth_features", False),
                           sector_opts=sector_opts(s) if getattr(s, "sector_features", False) else None,
                           breadth_opts=breadth_opts(s) if getattr(s, "breadth_features", False) else None)
    feats = add_shape(feats)
    members = None
    if getattr(s, "universe_members_file", ""):
        from ce.data.members import load_members
        members = load_members(s.universe_members_file, getattr(s, "universe_members_changes", "") or None)
    uni = point_in_time_universe(prices, s.universe_size, s.liquidity_window, s.min_history, members=members)
    if universe_only:
        keep = _left_join(feats[["symbol", "date"]], uni, ["symbol", "date"])["in_universe"]
        feats = feats[keep.fillna(False).astype(bool).to_numpy()].reset_index(drop=True)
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
    df = _left_join(_left_join(feats, labs, ["symbol", "date"]), uni, ["symbol", "date"])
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
    """Path-check odds per (symbol, decision date), drawn once. Each stock's relative bars (and their logs) are
    worked out once for its whole history and sliced per decision, instead of per call; same numbers."""

    LOOKBACK = 250       # bars before the decision that path_check reads (its default)

    def __init__(self, prices: pd.DataFrame, s: Settings):
        self.s = s
        self.arr = {}
        for sym, g in prices.sort_values("date").groupby("symbol", sort=False):
            o, h, l, c = (g[k].to_numpy(float) for k in ("open", "high", "low", "close"))
            rel = relative_bars(o, h, l, c)
            self.arr[sym] = (g["date"].to_numpy(), c, rel, np.log(rel), np.log(rel[:, 3]))
        self.cache: dict = {}
        self.paths_drawn = 0

    def prob(self, sym, date, atr_t, decision) -> float:
        key = (sym, date)
        if key in self.cache:
            return self.cache[key]
        d, c, rel, log_rel, log_ret = self.arr[sym]
        i = int(np.searchsorted(d, np.datetime64(date), side="right"))  # bars up to and including the decision date
        rng = np.random.default_rng(zlib.crc32(f"{sym}|{date}".encode()))
        s0 = max(0, i - (self.LOOKBACK + 1))                   # first of the bars path_check would read
        if i - s0 < 60 or not np.isfinite(atr_t):
            p, n = np.nan, 0
        else:
            p, n = path_prob(rel[s0:i - 1], log_rel[s0:i - 1], log_ret[s0:i - 1], c[i - 1], atr_t, self.s.horizon,
                             self.s.target_atr, self.s.stop_atr, decision, rng, self.s.paths_initial, self.s.paths_max)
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
    if panel is None:
        # the panel's dates are the price file's dates; only universe rows are kept from here on anyway
        h_start = holdout_start(data["prices"]["date"], s.holdout_months)
        df = build_panel(data, s, universe_only=True)
    else:
        df = panel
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
    emb = effective_embargo(s.embargo_days, s.horizon)
    folds = walk_forward(df, s.train_years_min, s.test_months, emb, tdays)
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
        fit_idx, cal_idx = inner_split(df, train_idx, 12, emb, tdays)
        fit, cal = df.loc[fit_idx], df.loc[cal_idx].copy()
        base = float(train["label"].mean())
        if s.ensemble:
            assert not is_regression(s), "ensemble supports only the barrier target"
            # primary model (one LightGBM, or the `ensemble` average): fitted on `fit` to score the cal block (where an
            # ensemble's per-member calibrators are learned), refit on all of `train` to score the test block
            m_a = ens.fit_primary(fit[X_cols], train_target(fit, s), s)
            ens.calibrate_primary(m_a, cal[X_cols], train_target(cal, s))
            cal["p_primary"] = ens.predict_primary(m_a, cal[X_cols])
            m_full = ens.share_calibration(ens.fit_primary(train[X_cols], train_target(train, s), s), m_a)
            test["p_primary"] = ens.predict_primary(m_full, test[X_cols])
            imp = ens.importance(m_full, X_cols)
        else:
            m_a = fit_primary(fit[X_cols], fit, s, s.seed)
            cal["p_primary"] = lgbm.predict(m_a, cal[X_cols])
            m_full = fit_primary(train[X_cols], train, s, s.seed)
            test["p_primary"] = lgbm.predict(m_full, test[X_cols])
            imp = lgbm.importance(m_full, X_cols)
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
        if is_regression(s):  # the cross-sectional primary score is also the ranked portfolio's score
            test["rank_score"] = test["p_primary"]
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
        history.append(test[HISTORY_COLS])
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
