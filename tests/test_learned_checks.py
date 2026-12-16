"""Learned specialist checks and data-driven vote margins.

- a specialist learns the sign the data shows, even when it is the opposite of the old hand-set rule;
- vote margins scale with the spread of a check's scores (no fixed 0.03);
- a specialist inside the walk-forward is fitted only on rows from before its test block;
- the live model, specialists included, survives a pickle round trip and scores the same afterwards.
"""
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.config import SETTINGS
from ce.confidence import checks as ck


def _frame(n=6000, seed=0, flip_after=None):
    """Synthetic rows where high VIX and an index below its 200-day average HELP (the hand rule says they hurt),
    and delivery spikes against the 5-day move help (the hand rule says with the move)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-01", periods=n // 10).repeat(10)
    df = pd.DataFrame({
        "date": dates[:n], "symbol": np.tile([f"S{i}" for i in range(10)], n // 10)[:n],
        "vix_pct": rng.uniform(0, 1, n), "idx_above_ma200": rng.integers(0, 2, n).astype(float),
        "idx_ret_20": rng.normal(0, 0.05, n), "rs_sector_60": rng.normal(0, 0.1, n), "rs_index_60": rng.normal(0, 0.1, n),
        "deliv_z": rng.normal(0, 1, n), "volume_z": rng.normal(0, 1, n), "ret_1": rng.normal(0, 0.02, n),
        "ret_5": rng.normal(0, 0.04, n)})
    z = 2.0 * (df["vix_pct"] - 0.5) - 1.0 * df["idx_above_ma200"] - 0.8 * df["deliv_z"] * np.sign(df["ret_5"])
    df["label"] = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-(z - 0.5)))).astype(float)
    if flip_after is not None:
        later = df["date"] >= flip_after
        df.loc[later, "label"] = 1 - df.loc[later, "label"]
    df["candidate"] = True
    return df


S = replace(SETTINGS, learned_checks=True)


def test_cross_market_specialist_learns_sign_opposite_to_hand_rule():
    df = _frame()
    sp = ck.Specialist("cross_market", S.specialist_Cs, S.specialist_winsor_q, S.specialist_val_share,
                       S.embargo_days).fit(df)
    co = sp.coefs()
    assert co["vix_pct"] > 0 and co["idx_above_ma200"] < 0   # data says high VIX / weak index help
    # the hand rule votes against high-VIX, below-trend rows; the specialist must score them above base
    bad_for_rule = df[(df["vix_pct"] > 0.85) & (df["idx_above_ma200"] == 0) & (df["idx_ret_20"] < 0)]
    _, rule_votes = ck.cross_market_rule(bad_for_rule)
    assert (rule_votes == -1).mean() > 0.5
    assert sp.predict(bad_for_rule).mean() > sp.base


def test_smart_money_specialist_learns_planted_sign():
    df = _frame(seed=1)
    sp = ck.Specialist("smart_money", embargo_days=S.embargo_days).fit(df)
    assert sp.coefs()["deliv_x_dir5"] < 0                    # opposite of the hand rule's +0.5 weight
    with_move = df[(df["deliv_z"] > 1.5) & (df["ret_5"] > 0)]
    s_rule, _ = ck.smart_money_rule(with_move)
    assert np.mean(s_rule) > 0                               # hand rule likes it ...
    assert sp.predict(with_move).mean() < sp.base            # ... the data does not


def test_learned_votes_follow_the_data_not_the_hand_rule():
    df = _frame(seed=2)
    sps = ck.fit_specialists(df, S)
    part, margins = ck.apply_votes(df.assign(p_paths=np.nan, la_win=np.nan, **{f"v_{c}": 0.0 for c in ("paths", "lookalike")}),
                                   {"paths": 0.4, "lookalike": 0.4}, S, sps)
    up = part["v_cross_market"] == 1
    down = part["v_cross_market"] == -1
    assert up.sum() > 100 and down.sum() > 100
    assert part.loc[up, "label"].mean() > part.loc[down, "label"].mean() + 0.1
    assert set(margins) == set(ck.MARGIN_CHECKS)
    assert not np.isfinite(margins["paths"])                 # no path scores -> that check never votes
    assert (part["v_paths"] == 0).all()


def test_margins_scale_with_the_data():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.02, 5000)
    m1 = ck.learn_margin(0.4 + x, S.vote_margin_sd)
    m3 = ck.learn_margin(0.4 + 3 * x, S.vote_margin_sd)
    assert m3 == pytest.approx(3 * m1, rel=1e-9)
    assert m1 == pytest.approx(S.vote_margin_sd * np.std(x), rel=1e-9)
    assert ck.learn_margin(np.full(100, 0.4), 0.5) == float("inf")   # no spread -> abstain
    assert (ck.vote_with_margin(np.full(10, 0.9), 0.4, float("inf")) == 0).all()
    # a wider margin never makes a check vote more often
    p = 0.4 + 3 * x
    assert (ck.vote_with_margin(p, 0.4, m3) != 0).sum() < (ck.vote_with_margin(p, 0.4, m1) != 0).sum()


def test_specialist_ignores_rows_after_the_cut():
    cut = pd.Timestamp("2016-06-01")
    a = _frame(seed=4)
    b = _frame(seed=4, flip_after=cut)                       # same past, opposite future
    sa = ck.fit_specialists(a[a["date"] < cut], S)
    sb = ck.fit_specialists(b[b["date"] < cut], S)
    probe = a[a["date"] >= cut]
    for n in ck.SPECIALISTS:
        assert sa[n].trained_until < cut
        np.testing.assert_allclose(sa[n].predict(probe), sb[n].predict(probe))


@pytest.mark.slow
def test_engine_fits_specialists_only_on_rows_before_test(small_market, monkeypatch):
    from ce.backtest import engine

    seen = []
    real = ck.fit_specialists

    def spy(train, s):
        seen.append(pd.Timestamp(train["date"].max()))
        return real(train, s)

    monkeypatch.setattr(ck, "fit_specialists", spy)
    s = replace(SETTINGS, universe_size=20, candidates_per_day=5, train_years_min=3, learned_checks=True)
    res = engine.run(small_market, s, max_folds=2)
    assert len(seen) == 2 * len(res.folds)
    for f in res.folds:
        ts = pd.Timestamp(f["test_start"])
        # two fits per fold (cal-time on `fit`, test-time on all of `train`): both end before the test block
        assert all(d < ts for d in seen[:2])
        seen = seen[2:]
        assert f["vote_margins"] is not None and set(f["vote_margins"]) == set(ck.MARGIN_CHECKS)
        assert f["specialists"] and "cross_market" in f["specialists"]


@pytest.mark.slow
def test_live_model_round_trips_through_pickle(small_market, tmp_path):
    from ce.backtest.engine import build_panel
    from ce.backtest.walkforward import holdout_start
    from ce.learning import loop
    from ce.ledger.ledger import Ledger

    s = replace(SETTINGS, data_dir=tmp_path / "data", reports_dir=tmp_path / "reports",
                ledger_path=tmp_path / "data" / "ledger.jsonl", universe_size=20, candidates_per_day=6,
                train_years_min=3, learned_checks=True)
    panel = build_panel(small_market, s)
    h = holdout_start(panel["date"], s.holdout_months)
    d = pd.Timestamp(sorted(x for x in panel["date"].unique() if x < h)[-1])
    prices = small_market["prices"][small_market["prices"]["date"] <= d]
    ledger = Ledger(s.ledger_path)
    lm = loop.train_live(panel[panel["date"] <= d], s, ledger, prices, "test", d)
    assert lm.specialists and set(lm.specialists) == set(ck.SPECIALISTS)
    assert lm.vote_margins and set(lm.vote_margins) == set(ck.MARGIN_CHECKS)
    lm2 = loop.load_live(s)
    assert isinstance(lm2.specialists["cross_market"], ck.Specialist)
    a = loop.predict_day(panel[panel["date"] <= d], lm, prices, s, Ledger(tmp_path / "a.jsonl"), d, log_it=False)
    b = loop.predict_day(panel[panel["date"] <= d], pickle.loads(pickle.dumps(lm2)), prices, s,
                         Ledger(tmp_path / "b.jsonl"), d, log_it=False)
    assert len(a) == s.candidates_per_day
    pd.testing.assert_frame_equal(a.drop(columns=["model_trained_until"]), b.drop(columns=["model_trained_until"]))
    ev = [e["payload"] for e in ledger.events("model_change") if e["payload"].get("event") == "retrain"][-1]
    assert ev["vote_margins"] and ev["specialists"]
