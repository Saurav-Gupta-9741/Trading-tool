"""Learn the signal rules from data instead of fixing them by hand.

Each walk-forward fold picks the HIGH margin over break-even and the share of checks that must agree, from a
small grid in settings, using only outcomes that had fully resolved before the fold's first trading day
(the rolling out-of-sample record of earlier folds, topped up with the fold's own calibration block while that
record is still short). The rule chosen is the one with the best lower confidence bound on average R after
costs, so a rule that looked good on a handful of trades cannot win.

Research only. Not investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ce.confidence.checks import required_votes

POOL_COLS = ["date", "prob", "prob_raw", "agree", "n_active", "candidate", "r_mult", "label", "vix_pct", "idx_above_ma200"]

# Market moods a rule may be limited to. Which one (if any) is picked from past outcomes, never fixed by hand.
REGIMES = {
    "any": lambda d: np.ones(len(d), bool),
    "calm": lambda d: np.nan_to_num(d["vix_pct"].to_numpy(float), nan=0.5) <= 0.8,
    "stressed": lambda d: np.nan_to_num(d["vix_pct"].to_numpy(float), nan=0.5) > 0.8,
    "uptrend": lambda d: d["idx_above_ma200"].to_numpy(float) == 1,
    "downtrend": lambda d: d["idx_above_ma200"].to_numpy(float) == 0,
}


def in_regime(df: pd.DataFrame, name: str) -> np.ndarray:
    f = REGIMES.get(name or "any", REGIMES["any"])
    cols = {"vix_pct", "idx_above_ma200"}
    if not cols <= set(df.columns):
        return np.ones(len(df), bool)
    return f(df)


class Recalibrator:
    """Re-maps raw odds to the hit rates actually seen on past resolved signals (smooth and monotone). This is how the
    odds stay honest as markets change: each fold, and each live retrain, refits it on the newest resolved record."""

    def __init__(self, min_n: int = 1000):
        self.min_n = min_n
        self.cal = None

    def fit(self, raw: np.ndarray, y: np.ndarray) -> "Recalibrator":
        from ce.confidence.conformal import ProbCalibrator

        ok = np.isfinite(raw) & np.isfinite(y)
        if ok.sum() >= self.min_n:
            self.cal = ProbCalibrator(min_samples=self.min_n).fit(raw[ok], y[ok])
            if not self.cal.fitted:
                self.cal = None
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return self.cal.transform(raw) if self.cal is not None else np.asarray(raw, float)


def resolved_before(df: pd.DataFrame, cutoff: pd.Timestamp, tdays: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    """Rows whose outcome was known before ``cutoff``: entry at t+1 plus up to ``horizon`` days must end earlier."""
    if df is None or df.empty:
        return df.iloc[0:0] if df is not None else pd.DataFrame(columns=POOL_COLS)
    pos = tdays.searchsorted(pd.DatetimeIndex(df["date"]))
    cut = tdays.searchsorted(cutoff)
    return df[(pos + horizon + 1) < cut]


def lcb(r: np.ndarray, z: float = 1.0) -> float:
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return -np.inf
    return float(r.mean() - z * r.std(ddof=1) / np.sqrt(len(r)))


@dataclass
class Rules:
    margin: float
    high_frac: float
    low_frac: float
    source: str
    n_pool: int
    regime: str = "any"
    high_n: int = 0
    high_lcb: float = float("nan")
    low_n: int = 0
    low_lcb: float = float("nan")

    def as_dict(self) -> dict:
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.__dict__.items()}


def _need(frac: float, n_active: np.ndarray) -> np.ndarray:
    if frac <= 0:
        return np.zeros(len(n_active))
    return np.array([required_votes(frac, int(n)) for n in n_active])


def tune(pool: pd.DataFrame, be: float, s) -> Rules:
    """Pick (margin, high_frac) for HIGH and low_frac for LOW on the pool. Falls back to settings when the pool
    cannot support any rule with at least ``s.tune_min_signals`` past signals."""
    fall = Rules(0.10, s.high_frac, s.low_frac, "settings (not enough resolved history)", len(pool))
    if pool is None or pool.empty:
        return fall
    pool = pool[pool["candidate"].astype(bool) & np.isfinite(pool["prob"]) & np.isfinite(pool["r_mult"])]
    if len(pool) < s.tune_min_signals:
        return fall
    p, ag, na, r = (pool["prob"].to_numpy(float), pool["agree"].to_numpy(float),
                    pool["n_active"].to_numpy(int), pool["r_mult"].to_numpy(float))
    regimes = getattr(s, "tune_regimes", ("any",))
    masks = {g: in_regime(pool, g) for g in regimes}
    best_hi = (-np.inf, None, 0)
    for g, rm in masks.items():
        for f in s.tune_high_fracs:
            need = _need(f, na)
            for m in s.tune_margins:
                sel = rm & (p >= be + m) & (ag >= need)
                if sel.sum() < s.tune_min_signals:
                    continue
                v = lcb(r[sel])
                if v > best_hi[0]:
                    best_hi = (v, (m, f, g), int(sel.sum()))
    g = best_hi[1][2] if best_hi[1] is not None else "any"
    best_lo = (-np.inf, None, 0)
    for f in s.tune_low_fracs:
        sel = masks.get(g, masks[next(iter(masks))]) & (p >= be) & (ag >= _need(f, na))
        if sel.sum() < s.tune_min_signals:
            continue
        v = lcb(r[sel])
        if v > best_lo[0]:
            best_lo = (v, f, int(sel.sum()))
    if best_hi[1] is None and best_lo[1] is None:
        return fall
    m, hf, g = best_hi[1] if best_hi[1] is not None else (0.10, s.high_frac, "any")
    lf = best_lo[1] if best_lo[1] is not None else s.low_frac
    return Rules(m, hf, lf, "learned", len(pool), g, best_hi[2], best_hi[0], best_lo[2], best_lo[0])


@dataclass
class Skill:
    """Does the ranking still work? Measured on past signals whose outcomes were known before the decision."""
    auc: float | None
    lcb: float | None
    n: int
    source: str
    ok: bool

    def as_dict(self) -> dict:
        return {"auc": self.auc, "lcb": self.lcb, "n": self.n, "source": self.source, "ok": self.ok}


def ranking_skill(score: np.ndarray, label: np.ndarray, source: str, min_n: int, z: float = 1.645) -> Skill:
    """AUC of the odds against what happened, with a one-sided lower bound (Hanley-McNeil standard error).

    The gate opens only when the lower bound is above 0.5, i.e. when past out-of-sample signals show, with about 95%
    confidence, that higher odds really did hit more often. 0.5 is not a tuned number: it is what a coin flip scores.
    With fewer than ``min_n`` resolved rows there is no evidence either way and the gate stays shut.
    """
    from sklearn.metrics import roc_auc_score

    score, label = np.asarray(score, float), np.asarray(label, float)
    m = np.isfinite(score) & np.isfinite(label)
    score, label = score[m], label[m]
    n = int(len(label))
    n1 = int(label.sum())
    n0 = n - n1
    if n < min_n or n1 < 10 or n0 < 10:
        return Skill(None, None, n, source, False)
    a = float(roc_auc_score(label, score))
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = float(np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)))
    lcb = a - z * se
    return Skill(a, lcb, n, source, bool(lcb > 0.5))
