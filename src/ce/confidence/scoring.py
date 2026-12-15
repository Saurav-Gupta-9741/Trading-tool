"""Combine the primary model and the checks into one calibrated probability, then into HIGH / LOW / NO TRADE.

A small logistic "stacker" learns how much each check is worth from resolved outcomes (this is how the engine
learns over time), and a smooth (Platt) calibrator turns its output into honest odds. Both are fit on an earlier,
out-of-sample block (time-split in two halves so the calibrator never sees the stacker's own fit data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ce.confidence.conformal import ProbCalibrator

STACK_COLS = ["s_primary", "s_paths", "s_lookalike", "s_llm_judge", "s_smart_money", "s_cross_market"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def wilson_lower(k: float, n: float, z: float = 1.645) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - r) / den)


class Stacker:
    def __init__(self, active: dict[str, float]):
        self.active = dict(active)  # check -> weight multiplier (0 = dropped by the learning loop)
        self.lr = None
        self.cal = ProbCalibrator(min_samples=200)
        self.cal_primary = ProbCalibrator(min_samples=300)

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        X = df[STACK_COLS].to_numpy(float).copy()
        for j, c in enumerate(STACK_COLS[1:], start=1):
            if self.active.get(c[2:], 0) == 0:
                X[:, j] = 0.0
        return np.nan_to_num(X)

    def fit(self, cal: pd.DataFrame) -> "Stacker":
        cal = cal.sort_values("date")
        self.cal_primary.fit(cal["p_primary"].to_numpy(), cal["label"].to_numpy(float))
        cand = cal[cal["candidate"]]
        if len(cand) < 400:
            return self
        half = cand["date"].iloc[len(cand) // 2]
        a, b = cand[cand["date"] < half], cand[cand["date"] >= half]
        self.lr = LogisticRegression(C=0.5, max_iter=500).fit(self._X(a), a["label"].to_numpy(int))
        self.cal.fit(self.lr.decision_function(self._X(b)), b["label"].to_numpy(float))
        return self

    def weights(self) -> dict[str, float]:
        if self.lr is None:
            return {c: np.nan for c in STACK_COLS}
        return dict(zip(STACK_COLS, self.lr.coef_[0].round(4).tolist()))

    def prob(self, df: pd.DataFrame) -> np.ndarray:
        p_all = self.cal_primary.transform(df["p_primary"].to_numpy())
        if self.lr is None:
            return p_all
        out = p_all.copy()
        c = df["candidate"].to_numpy(bool)
        if c.any():
            out[c] = self.cal.transform(self.lr.decision_function(self._X(df[c])))
        return out


def thresholds(cal: pd.DataFrame, prob: np.ndarray, target_precision: float | None, margin: float = 0.10,
               min_n: int = 30) -> tuple[float, float, float]:
    """LOW threshold = break-even probability implied by the realised average win and loss (in R, after costs).
    HIGH threshold = break-even + margin, or, with a precision target, the lowest probability whose Wilson lower
    bound of hit rate on the calibration block meets the target (no HIGH at all if none does)."""
    r, y = cal["r_mult"].to_numpy(float), cal["label"].to_numpy(float)
    win = np.nanmean(r[y == 1]) if (y == 1).any() else 2.0
    loss = -np.nanmean(r[y == 0]) if (y == 0).any() else 1.0
    be = float(loss / (win + loss)) if win + loss > 0 else 0.5
    thr_low = be
    thr_high = be + margin
    if target_precision is not None:
        ok = np.isfinite(prob) & cal["candidate"].to_numpy(bool)
        p, yy = prob[ok], y[ok]
        thr_high = np.inf
        for t in np.unique(np.round(p, 3)):
            m = p >= t
            if m.sum() < min_n:
                break
            if wilson_lower(yy[m].sum(), m.sum()) >= target_precision:
                thr_high = float(t)
                break
    return thr_low, thr_high, be
