"""Reporting bugs found in the review of the one-time locked-year test (reports/final_check_review.md)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ce.backtest.ranked import hedged
from ce.backtest.report import gate

ROOT = Path(__file__).resolve().parents[1]


def test_gate_does_not_pass_index_checks_for_a_book_that_never_traded():
    # India's locked-year engine made 0 HIGH signals; its empty HIGH book (0%) was marked as beating a falling index
    rep = json.loads((ROOT / "reports/final/engine_in.json").read_text())
    assert rep["portfolio"]["HIGH"]["trades"] == 0
    g = gate(rep)
    assert g["v1.0"]["beats_nifty_after_costs"] is False
    assert g["v1.0"]["drawdown_below_nifty"] is False
    assert g["v1.0_pass"] is False and g["v1.1_pass"] is False


def test_gate_still_judges_a_book_that_traded():
    rep = json.loads((ROOT / "reports/final/engine_us.json").read_text())
    g = gate(rep)
    assert rep["portfolio"]["HIGH"]["trades"] > 0
    assert g["v1.0"]["drawdown_below_nifty"] is True       # -4.3% vs the index's -11.1%, as saved
    assert g["v1.0"]["beats_nifty_after_costs"] is False


def test_hedged_t_uses_whole_20_day_blocks_only():
    # 231 days = 11 whole blocks + 11 days; the 11-day tail must not count as a 12th block
    n = 232
    idx = pd.bdate_range("2025-12-01", periods=n)
    rng = np.random.default_rng(3)
    r = 0.001 + 0.01 * rng.standard_normal(n)
    r[0] = 0.0
    eq = pd.Series(np.cumprod(1 + r), idx)
    b = pd.Series(1.0, idx)                                  # flat benchmark: hedged return = own return
    h = hedged(eq, b, fixed_beta=1.0)
    d = eq.pct_change().dropna()
    assert h["days"] == 231
    blk = np.log1p(d.iloc[:220]).to_numpy().reshape(11, 20).sum(1)
    assert abs(h["t"] - blk.mean() / blk.std(ddof=1) * np.sqrt(11)) < 1e-9
