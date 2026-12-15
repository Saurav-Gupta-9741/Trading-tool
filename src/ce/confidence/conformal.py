"""Check #7: honest probabilities and price ranges.

* Probability calibration (what "70%" means): isotonic regression fit ONLY on earlier, out-of-sample predictions.
* Price range (target range on the card): MAPIE split-conformal interval around a forward-return regressor, also fit
  only on the earlier calibration block. Coverage is measured on the test block and reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


class ProbCalibrator:
    def __init__(self, min_samples: int = 300):
        self.min_samples = min_samples
        self.iso: IsotonicRegression | None = None

    def fit(self, score: np.ndarray, y: np.ndarray) -> "ProbCalibrator":
        ok = np.isfinite(score) & np.isfinite(y)
        if ok.sum() >= self.min_samples:
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(score[ok], y[ok])
        return self

    def transform(self, score: np.ndarray) -> np.ndarray:
        if self.iso is None:
            return np.asarray(score, float)
        out = np.full(len(score), np.nan)
        ok = np.isfinite(score)
        out[ok] = self.iso.predict(score[ok])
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

    def fit(self, X_fit, y_fit, X_cal, y_cal, seed: int = 7) -> "PriceRange":
        import lightgbm as lgb
        from mapie.regression import SplitConformalRegressor

        reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=300,
                                verbose=-1, n_jobs=4, random_state=seed).fit(X_fit, y_fit)
        self.scr = SplitConformalRegressor(estimator=reg, confidence_level=self.confidence, prefit=True)
        self.scr.conformalize(X_cal, y_cal)
        return self

    def interval(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred, iv = self.scr.predict_interval(X)
        return pred, iv[:, 0, 0], iv[:, 1, 0]
