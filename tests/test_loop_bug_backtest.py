"""Bug-hunt round (backtest, labels, ranked portfolio): each test pins a defect that biased a reported number."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ce.backtest.ranked import hedged, risk_split, simulate_ranked
from ce.config import SETTINGS
from ce.learning.tuning import resolved_before


# 1) resolved_before counted `horizon` days on the MARKET calendar. A stock with missing bars (halt, suspension,
#    missing file) needs more market days to finish its 20 bars, so its outcome could still be unknown at the cutoff
#    and yet be used to recalibrate the odds and tune the HIGH rules (look-ahead). The row's own label_end decides.
def test_resolved_before_respects_the_rows_own_label_end():
    tdays = pd.bdate_range("2021-01-01", periods=100)
    df = pd.DataFrame({"date": [tdays[10], tdays[11]], "label_end": [tdays[45], tdays[31]]})
    out = resolved_before(df, tdays[40], tdays, horizon=20)
    # row 0: decided on day 10 but its stock missed bars; its 20th bar is day 45, after the cutoff
    assert list(out["date"]) == [tdays[11]]


def test_engine_history_keeps_label_end_for_resolved_before():
    from ce.backtest import engine

    assert "label_end" in engine.HISTORY_COLS


# 2) The ranked portfolio ran up to `rank_every` trading days past the last decision, whatever that date was. With a
#    rebalance interval longer than the label horizon this read prices past the research window (into the locked
#    holdout). The curve must stop at the last date any out-of-sample row's outcome window reaches.
def test_ranked_never_marks_past_the_last_label_end():
    D = pd.bdate_range("2022-01-03", periods=40)
    s = replace(SETTINGS, rank_n=1, rank_every=30, rank_buffer=1.0, capital=1_000_000.0, cost_round_trip=0.004)
    oos = pd.DataFrame({"date": D[:5], "symbol": "A", "fwd_mid": 1.0, "label_end": D[25]})
    close = np.where(np.arange(40) <= 25, 100.0, 300.0)          # a jump inside the "holdout"
    prices = pd.DataFrame({"date": D, "symbol": "A", "open": close, "close": close})
    eq, _, st = simulate_ranked(oos, prices, s)
    assert eq.index[-1] <= D[25]
    assert st["total_return"] < 0.0                                # only costs: the later jump is not seen


# 3) hedged() and risk_split() annualised with a fixed 250 days. The NSE mirror has ~240 trading days a year (some
#    files are missing), so the hedged CAGR, alpha per year and volatility were overstated by about 4%. The number of
#    periods per year must come from the dates.
def _curves(skip_every=12, years=4, daily=0.001):
    d = pd.bdate_range("2016-01-01", periods=int(261 * years))
    d = d[np.arange(len(d)) % skip_every != 0]                      # ~261 x 11/12 = ~240 days a year
    rng = np.random.default_rng(0)
    r = daily + 0.01 * rng.standard_normal(len(d))
    r[0] = 0.0
    eq = pd.Series(1e6 * np.cumprod(1 + r), index=d)
    bench = pd.Series(1e6, index=d, dtype=float)                   # flat benchmark: hedged return = own return
    return eq, bench, r


def test_hedged_cagr_uses_the_real_number_of_trading_days():
    eq, bench, _ = _curves()
    h = hedged(eq, bench, fixed_beta=1.0)
    # the hedged series starts one day in (first return); compare with the true annual growth of that span
    span = eq.iloc[1:]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    true = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    assert abs(h["cagr"] - true) < 0.0005, (h["cagr"], true, len(span))


def test_risk_split_vol_uses_the_real_number_of_trading_days():
    eq, _, r = _curves()
    bench = pd.Series(1e6 * np.cumprod(1 + 0.5 * r + 0.002 * np.sin(np.arange(len(r)))), index=eq.index)
    out = risk_split(eq, bench)
    per_year = (len(eq) - 1) / ((eq.index[-1] - eq.index[0]).days / 365.25)
    assert abs(out["vol"] - eq.pct_change().std() * np.sqrt(per_year)) < 1e-9
