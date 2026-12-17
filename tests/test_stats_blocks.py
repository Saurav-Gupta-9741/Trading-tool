"""Overlap-aware statistics: block bootstrap over trading days (report, stress), block standard error (tuning)."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.report import boot_ci, trade_stats
from ce.backtest.stress import block_boot_means, block_day_weights, day_index, mean_ci
from ce.config import Settings
from ce.learning.tuning import lcb, ranking_skill

H = Settings().horizon


def _episodes(n_ep=60, rep=H, seed=3):
    """n_ep independent outcomes, each repeated on ``rep`` consecutive trading days (overlapping outcome windows)."""
    rng = np.random.default_rng(seed)
    ep = np.where(rng.random(n_ep) < 0.45, 2.0, -1.0)
    x = np.repeat(ep, rep)
    dates = pd.bdate_range("2021-01-04", periods=len(x)).to_numpy()
    return ep, x, dates


def test_day_index_counts_trading_days_and_ignores_row_order():
    d = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-05", "2024-01-12"]).to_numpy()
    assert day_index(d).tolist() == [0, 1, 0, 5]
    assert day_index(None, 3).tolist() == [0, 1, 2]
    assert day_index(pd.to_datetime(["2024-01-05", None, "2024-01-09"]).to_numpy()).tolist() == [0, 2, 2]


def test_block_weights_cover_the_span_once_per_draw():
    w, _ = block_day_weights(np.arange(100), 20, 50, 0)
    assert w.shape == (50, 100) and np.all(w.sum(1) == 100) and np.all(w >= 0)


def test_boot_ci_is_seeded_and_order_free_with_dates():
    _, x, dates = _episodes()
    perm = np.random.default_rng(0).permutation(len(x))
    a = boot_ci(x, dates=dates)
    assert a == boot_ci(x, dates=dates)
    assert a == pytest.approx(boot_ci(x[perm], dates=dates[perm]))


def test_overlapping_rows_get_the_width_of_their_independent_episodes():
    ep, x, dates = _episodes()
    rng = np.random.default_rng(0)
    honest = np.diff(np.quantile(rng.choice(ep, (4000, len(ep))).mean(1), [0.025, 0.975]))[0]
    lo, hi = boot_ci(x, dates=dates)
    assert hi - lo >= 0.7 * honest
    _, lo2, hi2 = mean_ci(x, dates)
    assert hi2 - lo2 >= 0.7 * honest


def test_block_bootstrap_does_not_inflate_independent_rows():
    rng = np.random.default_rng(5)
    x = rng.normal(0.1, 1.0, 1000)
    dates = pd.bdate_range("2018-01-01", periods=len(x)).to_numpy()
    lo, hi = boot_ci(x, dates=dates)
    se = x.std(ddof=1) / np.sqrt(len(x))
    assert 0.75 * 3.92 * se < hi - lo < 1.3 * 3.92 * se


def test_trade_stats_hit_interval_is_block_bootstrapped():
    ep, x, dates = _episodes()
    rows = pd.DataFrame({"date": dates, "label": (x > 0).astype(float), "r_mult": x, "ret_net": x / 100,
                         "hold_days": 10})
    st = trade_stats(rows, 0.004, block=H)
    lo, hi = st["hit_ci"]
    p = (ep > 0).mean()
    wilson_rows_width = 2 * 1.96 * np.sqrt(p * (1 - p) / len(x))
    assert lo <= st["hit_rate"] <= hi
    assert hi - lo > 2.5 * wilson_rows_width          # rows overlap ~20-fold, so ~sqrt(20) wider
    assert st["avg_R_ci"][0] < st["avg_R"] < st["avg_R_ci"][1]
    tiny = trade_stats(rows.head(3), 0.004)             # too few to bootstrap: Wilson fallback, still an interval
    assert 0 <= tiny["hit_ci"][0] <= tiny["hit_ci"][1] <= 1


def test_lcb_penalises_overlap():
    ep, x, dates = _episodes()
    day = day_index(dates)
    iid = x.mean() - x.std(ddof=1) / np.sqrt(len(x))
    honest = ep.mean() - ep.std(ddof=1) / np.sqrt(len(ep))
    v = lcb(x, day=day, block=H)
    assert v < iid and v <= honest + 0.3 * (iid - honest)
    # independent rows: about the row-wise bound
    rng = np.random.default_rng(1)
    r = rng.normal(0.2, 1.0, 2000)
    d = day_index(pd.bdate_range("2015-01-01", periods=len(r)).to_numpy())
    assert lcb(r, day=d, block=H) == pytest.approx(r.mean() - r.std(ddof=1) / np.sqrt(len(r)), abs=0.02)


def test_ranking_skill_widens_for_overlapping_rows():
    rng = np.random.default_rng(2)
    n_ep = 120
    s_ep = rng.uniform(size=n_ep)
    y_ep = (rng.uniform(size=n_ep) < 0.2 + 0.3 * s_ep).astype(float)
    score, label = np.repeat(s_ep, H), np.repeat(y_ep, H)
    dates = pd.bdate_range("2019-01-01", periods=len(score)).to_numpy()
    rowwise = ranking_skill(score, label, "t", 300, dates=dates, block=1)
    blocked = ranking_skill(score, label, "t", 300, dates=dates)
    no_dates = ranking_skill(score, label, "t", 300)
    assert blocked.auc == rowwise.auc == no_dates.auc
    gap_row, gap_blk, gap_nd = (rowwise.auc - rowwise.lcb), (blocked.auc - blocked.lcb), (no_dates.auc - no_dates.lcb)
    assert gap_blk > 2.5 * gap_row and gap_nd > 2.5 * gap_row
    assert blocked == ranking_skill(score, label, "t", 300, dates=dates)      # seeded


def test_ranking_skill_bootstrap_agrees_with_hanley_mcneil_on_independent_rows():
    rng = np.random.default_rng(0)
    score = rng.uniform(size=3000)
    label = (rng.uniform(size=3000) < 0.2 + 0.3 * score).astype(float)
    dates = np.repeat(pd.bdate_range("2017-01-02", periods=300).to_numpy(), 10)
    sk = ranking_skill(score, label, "t", 300, dates=dates, block=H)
    a = sk.auc
    n1, n0 = label.sum(), len(label) - label.sum()
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    hm = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
    assert (a - sk.lcb) / 1.645 == pytest.approx(hm, rel=0.35)


def test_block_boot_means_ratio_matches_mean():
    x = np.arange(200.0)
    bm = block_boot_means(x, np.arange(200), 20, 500, 0)
    assert abs(np.nanmean(bm) - x.mean()) < 5
