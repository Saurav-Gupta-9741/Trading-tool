"""AUDIT (expected to FAIL on current code): confidence intervals treat overlapping 20-day trades as independent.

A HIGH signal on the same stock on consecutive days shares almost the whole 20-day outcome window, so 20 such rows
carry roughly the information of ONE trade. report.boot_ci (used for avg_R_ci and the v1.1 gate
"expectancy_lower_bound>0") and report's Wilson hit-rate interval resample rows; stress.mean_ci resamples days, which
handles same-day clustering but not overlap across consecutive days. Here 40 independent outcomes are each repeated on
20 consecutive days: an honest interval must be about as wide as the one for the 40 independent outcomes.
"""
import numpy as np
import pandas as pd

from ce.backtest.report import boot_ci
from ce.backtest.stress import mean_ci

REP = 20


def _clustered(n_indep=40, seed=1):
    rng = np.random.default_rng(seed)
    indep = np.where(rng.random(n_indep) < 0.4, 2.0, -1.0)      # one R outcome per independent episode
    x = np.repeat(indep, REP)                                     # 20 overlapping daily signals per episode
    dates = pd.bdate_range("2020-01-01", periods=len(x)).to_numpy()
    return indep, x, dates


def test_report_boot_ci_not_narrowed_by_overlapping_rows():
    indep, x, _ = _clustered()
    lo_i, hi_i = boot_ci(indep)
    lo_x, hi_x = boot_ci(x)
    # currently ~1/sqrt(20) = 0.22 of the honest width
    assert (hi_x - lo_x) >= 0.7 * (hi_i - lo_i), ((hi_x - lo_x), (hi_i - lo_i))


def test_stress_day_bootstrap_not_narrowed_by_overlap_across_days():
    indep, x, dates = _clustered()
    _, lo_i, hi_i = mean_ci(indep, pd.bdate_range("2020-01-01", periods=len(indep)).to_numpy())
    _, lo_x, hi_x = mean_ci(x, dates)
    assert (hi_x - lo_x) >= 0.7 * (hi_i - lo_i), ((hi_x - lo_x), (hi_i - lo_i))
