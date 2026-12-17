"""Overfitting check across many tried versions (Bailey and Lopez de Prado, "The Deflated Sharpe Ratio", 2014).

When many versions are tried on the same years, the best one looks good partly by luck. The deflated Sharpe ratio
asks: how likely is it that the chosen version's true Sharpe ratio is above zero, after allowing for the number of
versions tried, how much their Sharpe ratios varied, the length of the record, and fat tails?
A value of 0.95 or more is the usual bar. Nothing here is tuned; every input comes from the results themselves.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649015329


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    """Sharpe ratio (per period) the best of n_trials versions would show by luck alone when none has skill."""
    if n_trials < 2 or sr_var <= 0:
        return 0.0
    a = norm.ppf(1 - 1 / n_trials)
    b = norm.ppf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_var) * ((1 - EULER) * a + EULER * b)


def probabilistic_sharpe(returns: np.ndarray, benchmark_sr: float = 0.0) -> float:
    """Probability that the true per-period Sharpe ratio is above benchmark_sr, given skew and fat tails."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if len(r) < 10 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    den = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
    return float(norm.cdf((sr - benchmark_sr) * math.sqrt(len(r) - 1) / den))


def deflated_sharpe(chosen: np.ndarray, trial_sharpes: list[float]) -> dict:
    """chosen: per-period returns of the version that was picked (use non-overlapping periods, e.g. 20-day blocks).
    trial_sharpes: per-period Sharpe ratios of every version tried, the chosen one included."""
    srs = np.asarray([x for x in trial_sharpes if np.isfinite(x)], float)
    sr0 = expected_max_sharpe(len(srs), float(srs.var(ddof=1)) if len(srs) > 1 else 0.0)
    r = np.asarray(chosen, float)
    r = r[np.isfinite(r)]
    sr = float(r.mean() / r.std(ddof=1)) if len(r) > 1 and r.std(ddof=1) > 0 else float("nan")
    return {"n_trials": int(len(srs)), "sharpe_per_period": sr, "luck_bar_per_period": sr0,
            "deflated_sharpe": probabilistic_sharpe(r, sr0), "plain_sharpe_prob": probabilistic_sharpe(r, 0.0),
            "periods": int(len(r))}


def block_returns(eq, block: int = 20) -> np.ndarray:
    """Non-overlapping block returns of an equity curve (pandas Series)."""
    lr = np.log(eq).diff().dropna().to_numpy()
    n = len(lr) // block
    return np.expm1(lr[: n * block].reshape(n, block).sum(1)) if n else np.array([])
