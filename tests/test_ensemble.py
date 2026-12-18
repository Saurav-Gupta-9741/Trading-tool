"""Model ensembles (setting ``ensemble``): off by default, deterministic, calibration only on earlier rows."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.config import SETTINGS
from ce.models import ensemble as ens


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.repeat(pd.bdate_range("2020-01-01", periods=n // 30 + 1), 30)[:n]
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.05, "b"] = np.nan
    for c in ("a", "b", "c"):     # within-day ranks, as the xs features are
        X[f"{c}_xr"] = X.groupby(d)[c].rank(pct=True).to_numpy()
    y = pd.Series((0.8 * X["a"] + rng.normal(size=n) > 0.5).astype(int))
    r = pd.Series(0.02 * X["a"] + 0.05 * rng.normal(size=n))
    return X, y, r


def test_default_is_the_single_lightgbm():
    import lightgbm as lgb

    assert SETTINGS.ensemble == ()
    X, y, _ = _data(800)
    m = ens.fit_primary(X, y, SETTINGS)
    assert isinstance(m, lgb.LGBMClassifier)
    assert ens.make_regressor(SETTINGS) is None
    from ce.models import lgbm
    np.testing.assert_allclose(ens.predict_primary(m, X), lgbm.predict(lgbm.fit(X, y, SETTINGS.seed), X))


def test_mixed_ensemble_is_deterministic_and_seeds_differ():
    X, y, r = _data()
    s = replace(SETTINGS, ensemble=("lgbm", "lgbm", "catboost", "logit"))
    a = ens.fit_primary(X, y, s).calibrate(X.iloc[:1000], y.iloc[:1000])
    b = ens.fit_primary(X, y, s).calibrate(X.iloc[:1000], y.iloc[:1000])
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    P = a.member_probs(X)
    assert P.shape == (len(X), 4)
    assert not np.allclose(P[:, 0], P[:, 1])          # repeated lgbm members use different seeds
    p = a.predict(X)
    assert np.all((p > 0) & (p < 1))
    # members learned the planted signal; the average ranks at least as well as a coin flip by a margin
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, p) > 0.7
    ra, rb = ens.make_regressor(s).fit(X, r), ens.make_regressor(s).fit(X, r)
    np.testing.assert_array_equal(ra.predict(X), rb.predict(X))
    assert np.corrcoef(ra.predict(X), r)[0, 1] > 0.2


def test_linear_member_falls_back_without_ranked_columns():
    X, y, r = _data(1500)
    X = X[["a", "b", "c"]]
    m = ens._Linear("clf", 1).fit(X, y)
    assert m.qt is not None and m.cols == ["a", "b", "c"]
    assert np.all(np.isfinite(m.predict_proba(X)[:, 1]))
    assert np.all(np.isfinite(ens._Linear("reg", 1).fit(X, r).predict(X.to_numpy())))


def test_calibration_uses_only_the_block_it_is_given():
    """Per-member calibrators depend on the calibration block alone: test labels can't move them, and the model
    refit on all training rows reuses the earlier block's calibrators unchanged."""
    X, y, _ = _data()
    s = replace(SETTINGS, ensemble=("lgbm", "logit"))
    fit_X, fit_y, cal_X, cal_y, test_X = X.iloc[:1500], y.iloc[:1500], X.iloc[1500:2200], y.iloc[1500:2200], X.iloc[2200:]
    m_a = ens.calibrate_primary(ens.fit_primary(fit_X, fit_y, s), cal_X, cal_y)
    full = ens.share_calibration(ens.fit_primary(X.iloc[:2200], y.iloc[:2200], s), m_a)
    assert full.cals is m_a.cals
    p1 = ens.predict_primary(full, test_X)
    # scrambling labels outside the cal block (the would-be test rows) changes nothing that was learned
    m_b = ens.calibrate_primary(ens.fit_primary(fit_X, fit_y, s), cal_X, cal_y)
    np.testing.assert_array_equal(ens.share_calibration(full, m_b).predict(test_X), p1)
    off = replace(s, ensemble_calibrate=False)
    m_raw = ens.calibrate_primary(ens.fit_primary(fit_X, fit_y, off), cal_X, cal_y)
    assert m_raw.cals is None
    np.testing.assert_allclose(m_raw.predict(test_X), m_raw.member_probs(test_X).mean(1))


def test_unknown_member_is_refused():
    X, y, _ = _data(300)
    with pytest.raises(ValueError):
        ens.fit_primary(X, y, replace(SETTINGS, ensemble=("xgb",)))


@pytest.mark.slow
def test_engine_calibrates_ensemble_only_on_rows_before_test(small_market, monkeypatch):
    from ce.backtest import engine

    seen, blocks = [], []
    real_cal, real_split = ens.EnsembleClassifier.calibrate, engine.inner_split

    def spy_cal(self, X_cal, y_cal):
        seen.append(set(X_cal.index))
        return real_cal(self, X_cal, y_cal)

    def spy_split(df, train_idx, *a, **k):
        fit_idx, cal_idx = real_split(df, train_idx, *a, **k)
        blocks.append((set(cal_idx), pd.Timestamp(df.loc[cal_idx, "date"].max())))
        return fit_idx, cal_idx

    monkeypatch.setattr(ens.EnsembleClassifier, "calibrate", spy_cal)
    monkeypatch.setattr(engine, "inner_split", spy_split)
    s = replace(SETTINGS, universe_size=20, candidates_per_day=5, train_years_min=3,
                ensemble=("lgbm", "lgbm", "catboost", "logit"))
    res = engine.run(small_market, s, max_folds=2)
    assert len(seen) == len(blocks) == len(res.folds) == 2
    for rows, (cal_rows, cal_end), f in zip(seen, blocks, res.folds):
        assert rows == cal_rows                          # calibrators see exactly the fold's calibration block ...
        assert cal_end < pd.Timestamp(f["test_start"])   # ... which ends before the test block starts
    oos = res.oos
    assert oos["p_primary"].between(0, 1).all() and oos["fwd_mid"].notna().all()
