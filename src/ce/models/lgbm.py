"""Primary model: LightGBM classifier on the triple-barrier label."""
from __future__ import annotations

import numpy as np
import pandas as pd

PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)


def threads() -> int:
    """LightGBM threads: CE_THREADS env var (set it to 1 when running several backtests at once), default 4."""
    import os
    return max(1, int(os.environ.get("CE_THREADS", "4")))


def fit(X: pd.DataFrame, y: pd.Series, seed: int = 7):
    import lightgbm as lgb

    m = lgb.LGBMClassifier(**PARAMS, n_jobs=threads(), random_state=seed)
    m.fit(X, y)
    return m


def predict(model, X: pd.DataFrame) -> np.ndarray:
    """Primary score in (0, 1): the classifier's probability, or a regressor's prediction (e.g. an expected
    within-day percentile) clipped into (0, 1) so it can be read the same way downstream."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return np.clip(model.predict(X), 1e-3, 1 - 1e-3)


def importance(model, cols) -> pd.Series:
    return pd.Series(model.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)


def fit_regressor(X: pd.DataFrame, y: pd.Series, seed: int = 7):
    """Same shape of model as the classifier, for a continuous target (e.g. market-relative forward return)."""
    import lightgbm as lgb

    p = {k: v for k, v in PARAMS.items()}
    return lgb.LGBMRegressor(**p, n_jobs=threads(), random_state=seed).fit(X, y)
