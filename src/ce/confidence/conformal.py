"""Check #7: honest probabilities and price ranges.

* Probability calibration (what "70%" means): Platt scaling (smooth; isotonic optional) fit ONLY on earlier, out-of-sample predictions.
* Price range (target range on the card): MAPIE split-conformal interval around a forward-return regressor, also fit
  only on the earlier calibration block. Coverage is measured on the test block and reported.
"""
from __future__ import annotations

import numpy as np

from ce.models.lgbm import threads
import pandas as pd
from sklearn.isotonic import IsotonicRegression


class ProbCalibrator:
    """Monotone map from a model score to honest odds, fit only on earlier out-of-sample outcomes.

    Default is Platt scaling (a one-input logistic curve): smooth, so two different stocks never get the same odds
    just because they fell on one step, and steady with a few hundred outcomes. ``method="isotonic"`` is kept for
    comparison."""

    def __init__(self, min_samples: int = 300, method: str = "platt"):
        self.min_samples = min_samples
        self.method = method
        self.iso: IsotonicRegression | None = None
        self.lr = None
        self._prob_input = False

    def _x(self, score: np.ndarray) -> np.ndarray:
        s = np.asarray(score, float)
        if self._prob_input:
            s = np.clip(s, 1e-4, 1 - 1e-4)
            s = np.log(s / (1 - s))
        return s.reshape(-1, 1)

    def fit(self, score: np.ndarray, y: np.ndarray) -> "ProbCalibrator":
        score, y = np.asarray(score, float), np.asarray(y, float)
        ok = np.isfinite(score) & np.isfinite(y)
        if ok.sum() < self.min_samples or len(np.unique(y[ok])) < 2:
            return self
        if self.method == "isotonic":
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(score[ok], y[ok])
        else:
            from sklearn.linear_model import LogisticRegression

            self._prob_input = bool(score[ok].min() >= 0 and score[ok].max() <= 1)
            self.lr = LogisticRegression(C=1e4, max_iter=1000).fit(self._x(score[ok]), y[ok].astype(int))
        return self

    @property
    def fitted(self) -> bool:
        return self.iso is not None or self.lr is not None

    def transform(self, score: np.ndarray) -> np.ndarray:
        score = np.asarray(score, float)
        if not self.fitted:
            return score
        out = np.full(len(score), np.nan)
        ok = np.isfinite(score)
        if ok.any():
            out[ok] = self.iso.predict(score[ok]) if self.iso is not None else self.lr.predict_proba(self._x(score[ok]))[:, 1]
        return out


def reliability(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Reliability table and expected calibration error (percentage points)."""
    ok = np.isfinite(prob) & np.isfinite(y)
    p, yy = prob[ok], y[ok]
    if len(p) == 0:
        return pd.DataFrame(columns=["bin", "mean_pred", "hit_rate", "n"]), float("nan")
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    tab = pd.DataFrame({"b": b, "p": p, "y": yy}).groupby("b").agg(mean_pred=("p", "mean"), hit_rate=("y", "mean"),
                                                                   n=("y", "size")).reset_index()
    ece = float((tab["n"] * (tab["mean_pred"] - tab["hit_rate"]).abs()).sum() / tab["n"].sum() * 100)
    return tab.rename(columns={"b": "bin"}), ece


class PriceRange:
    """Conformal interval for the forward 20-day log return from entry."""

    def __init__(self, confidence: float = 0.8):
        self.confidence = confidence
        self.scr = None

    def fit(self, X_fit, y_fit, X_cal, y_cal, seed: int = 7, estimator=None) -> "PriceRange":
        """``estimator``: an unfitted sklearn-style regressor (e.g. the ``ensemble`` average); None = one LightGBM."""
        import lightgbm as lgb
        from mapie.regression import SplitConformalRegressor

        if estimator is None:
            reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=300,
                                    verbose=-1, n_jobs=threads(), random_state=seed).fit(X_fit, y_fit)
        else:
            reg = estimator.fit(X_fit, y_fit)
        self.scr = SplitConformalRegressor(estimator=reg, confidence_level=self.confidence, prefit=True)
        self.scr.conformalize(X_cal, y_cal)
        return self

    def interval(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred, iv = self.scr.predict_interval(X)
        return pred, iv[:, 0, 0], iv[:, 1, 0]
