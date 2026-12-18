"""Model ensembles for the primary classifier and the forward-return regressor (setting ``ensemble``).

``ensemble`` is a tuple of member names; ``()`` (the default) keeps today's single LightGBM exactly. A name may
repeat: each repeat gets its own seed, so repeated ``lgbm`` members differ in their row and feature subsamples
(bagging, which cuts variance). Members:

* ``lgbm``: LightGBM with the same parameters as the single model (``ce.models.lgbm.PARAMS``).
* ``catboost``: CatBoost, ordered boosting with symmetric trees: a different bias from LightGBM's leaf-wise trees.
* ``logit``: a regularised linear model on the within-day ranked features (``*_xr`` / ``*_rank``), logistic for
  the classifier and ridge for the regressor. Steady, and its mistakes differ from the trees'.

Classifier members are each Platt-calibrated (``calibrate``) on an earlier, out-of-sample block before their
probabilities are averaged, so a member whose raw scores are squashed (the linear one) counts as much as the others.
The engine learns those calibrators on the fold's calibration block, scored by members fitted on the earlier rows
only, and reuses them on the test block (``share_calibration``): calibration never sees a test row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from ce.models import lgbm

MEMBERS = ("lgbm", "catboost", "logit")
CB_PARAMS = dict(iterations=300, learning_rate=0.05, depth=6, l2_leaf_reg=10.0, rsm=0.7, bootstrap_type="Bernoulli",
                 subsample=0.7, verbose=0, allow_writing_files=False)
REG_PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=300, verbose=-1)


def _seed(base: int, i: int) -> int:
    return int(base) + 1009 * i


def _ranked_cols(cols) -> list[str]:
    return [c for c in cols if str(c).endswith("_xr") or str(c).endswith("_rank")]


class _Linear:
    """L2 linear model on ranked features (0..1 within each day; missing = 0.5, the middle). With fewer than three
    ranked columns available, every column is quantile-mapped to 0..1 on the training rows instead."""

    def __init__(self, kind: str, seed: int):
        self.kind, self.seed = kind, seed

    def _X(self, X) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X, float), columns=self.all_cols)
        A = X[self.cols].to_numpy(float, na_value=np.nan)
        if self.qt is None:
            return A
        A = np.where(np.isfinite(A), A, self.med)
        return self.qt.transform(A)

    def fit(self, X: pd.DataFrame, y) -> "_Linear":
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.preprocessing import QuantileTransformer

        self.all_cols = list(X.columns)
        cols = _ranked_cols(X.columns)
        self.qt = None
        if len(cols) < 3:
            cols = list(X.columns)
            A = X[cols].to_numpy(float, na_value=np.nan)
            self.med = np.nan_to_num(np.nanmedian(A, axis=0))
            A = np.where(np.isfinite(A), A, self.med)
            self.qt = QuantileTransformer(n_quantiles=200, subsample=100_000, random_state=self.seed).fit(A)
        self.cols = cols
        Z = np.nan_to_num(self._X(X), nan=0.5)
        y = np.asarray(y, float)
        if self.kind == "clf":
            self.m = LogisticRegression(C=0.1, max_iter=500).fit(Z, y.astype(int))
        else:
            lo, hi = np.nanquantile(y, [0.01, 0.99])    # fat tails would drag a least-squares fit
            self.m = Ridge(alpha=10.0).fit(Z, np.clip(y, lo, hi))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(np.nan_to_num(self._X(X), nan=0.5))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict(np.nan_to_num(self._X(X), nan=0.5))


def _fit_member(name: str, kind: str, X: pd.DataFrame, y, seed: int):
    if name == "lgbm":
        if kind == "clf":
            return lgbm.fit(X, y, seed)
        import lightgbm as lgb

        return lgb.LGBMRegressor(**REG_PARAMS, n_jobs=lgbm.threads(), random_state=seed).fit(X, y)
    if name == "catboost":
        import catboost as cb

        cls = cb.CatBoostClassifier if kind == "clf" else cb.CatBoostRegressor
        return cls(**CB_PARAMS, thread_count=lgbm.threads(), random_seed=seed).fit(X, np.asarray(y))
    if name == "logit":
        return _Linear(kind, seed).fit(X, y)
    raise ValueError(f"unknown ensemble member {name!r}; choose from {MEMBERS}")


class EnsembleClassifier:
    def __init__(self, names: tuple, seed: int = 7, calibrate: bool = True):
        self.names, self.seed, self.calibrate_on = tuple(names), seed, calibrate
        self.members: list = []
        self.cals: list | None = None

    def fit(self, X: pd.DataFrame, y) -> "EnsembleClassifier":
        self.members = [_fit_member(n, "clf", X, y, _seed(self.seed, i)) for i, n in enumerate(self.names)]
        return self

    def member_probs(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.members])

    def calibrate(self, X_cal: pd.DataFrame, y_cal) -> "EnsembleClassifier":
        """Fit one Platt map per member on an earlier, out-of-sample block."""
        from ce.confidence.conformal import ProbCalibrator

        if not self.calibrate_on:
            return self
        P = self.member_probs(X_cal)
        self.cals = [ProbCalibrator(min_samples=300).fit(P[:, j], np.asarray(y_cal, float)) for j in range(P.shape[1])]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        P = self.member_probs(X)
        if self.cals is not None:
            P = np.column_stack([c.transform(P[:, j]) for j, c in enumerate(self.cals)])
        return P.mean(axis=1)

    def importance(self, cols) -> pd.Series:
        g = [m.booster_.feature_importance("gain") for m in self.members if hasattr(m, "booster_")]
        if not g:
            return pd.Series(0.0, index=cols)
        return pd.Series(np.mean(g, axis=0), index=cols).sort_values(ascending=False)


class EnsembleRegressor(BaseEstimator, RegressorMixin):
    """Plain average of the members' predictions (all in return units). sklearn-shaped for MAPIE's prefit mode."""

    def __init__(self, names: tuple = ("lgbm",), seed: int = 7):
        self.names, self.seed = names, seed

    def fit(self, X, y):
        self.members_ = [_fit_member(n, "reg", X, y, _seed(self.seed, i)) for i, n in enumerate(self.names)]
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.members_]).mean(axis=1)


# --- the entry points the engine and the live loop call. With ``s.ensemble`` empty they are today's single model.

def fit_primary(X: pd.DataFrame, y, s):
    names = tuple(getattr(s, "ensemble", ()) or ())
    if not names:
        return lgbm.fit(X, y, s.seed)
    return EnsembleClassifier(names, s.seed, getattr(s, "ensemble_calibrate", True)).fit(X, y)


def predict_primary(model, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model, EnsembleClassifier):
        return model.predict(X)
    return lgbm.predict(model, X)


def calibrate_primary(model, X_cal: pd.DataFrame, y_cal):
    """Per-member calibration on an earlier block (no-op for the single model)."""
    if isinstance(model, EnsembleClassifier):
        model.calibrate(X_cal, y_cal)
    return model


def share_calibration(dst, src):
    """Give the model refit on all training rows the calibrators learned for the one fitted on the earlier part."""
    if isinstance(dst, EnsembleClassifier) and isinstance(src, EnsembleClassifier):
        dst.cals = src.cals
    return dst


def importance(model, cols) -> pd.Series:
    if isinstance(model, EnsembleClassifier):
        return model.importance(cols)
    return lgbm.importance(model, cols)


def make_regressor(s):
    """Unfitted forward-return regressor for the price range / ranked portfolio; None = the single LightGBM."""
    names = tuple(getattr(s, "ensemble", ()) or ())
    return EnsembleRegressor(names, s.seed) if names else None
