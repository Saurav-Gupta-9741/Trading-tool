"""Monthly cross-sectional rank model: no look-ahead, purge/embargo honoured, holdout untouched, costs on turnover."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.config import SETTINGS
from ce.data.store import build_synthetic
from ce.models import monthly_rank as mr

S = replace(SETTINGS, train_years_min=2, test_months=6, holdout_months=6, universe_size=20, embargo_days=5)


class Lin:
    """Cheap deterministic stand-in for the LightGBM fit (least squares on the ranked features)."""

    def __init__(self, X, y):
        self.w = np.linalg.lstsq(self._a(X), y.to_numpy(float), rcond=None)[0]

    @staticmethod
    def _a(X):
        return np.c_[np.nan_to_num(X.to_numpy(float), nan=0.5), np.ones(len(X))]

    def predict(self, X):
        return self._a(X) @ self.w


@pytest.fixture(scope="module")
def market():
    return build_synthetic("planted", n_stocks=24, seed=5, start="2010-01-01", end="2016-06-30")


def _scores(d):
    p = mr.build_panel(d, S)
    return mr.walk_forward_scores(p, d["prices"]["date"].unique(), S, fit=Lin)


def test_forward_return_is_next_open_to_open_and_label_end_is_known():
    days = pd.bdate_range("2024-01-01", periods=30)
    px = pd.DataFrame({"symbol": "A", "date": days, "open": np.arange(30) + 100.0})
    f = mr.forward_open_return(px, horizon=5)
    assert f["fwd"].iloc[0] == pytest.approx(106.0 / 101.0 - 1)      # open of t+6 over open of t+1
    assert f["label_end"].iloc[0] == days[6]
    assert f["fwd"].iloc[-6:].isna().all()                            # window cut short: no target
    assert f["label_end"].iloc[-1] == days[-1]                        # ... and never resolved before the last bar


def test_stock_that_stops_trading_keeps_its_last_windows_closed_at_its_last_close():
    """A stock delisted or merged while the market goes on must not drop out of the target (a silent survivorship
    hole: its last month, often a collapse, would vanish from training, the IC and every score test). Its open
    windows close at its last close, as the barrier labels and the ranked book do, and their outcome is known only
    once the market has traded a full window past that bar."""
    days = pd.bdate_range("2024-01-01", periods=60)
    a = pd.DataFrame({"symbol": "A", "date": days, "open": 100.0})               # trades to the end
    b = pd.DataFrame({"symbol": "B", "date": days[:30], "open": 100.0 - np.arange(30.0)})
    b["close"] = b["open"] - 0.5
    px = pd.concat([a.assign(close=100.0), b], ignore_index=True)
    f = mr.forward_open_return(px, horizon=5).set_index(["symbol", "date"])
    fb = f.loc["B"]
    # B's rows 24..28 have no open six bars on: they close at B's last close (70.5) from the next open
    for i in range(24, 29):
        assert fb["fwd"].iloc[i] == pytest.approx(70.5 / (100.0 - (i + 1)) - 1)
        assert fb["label_end"].iloc[i] >= days[29 + 5 + 1]       # known only after a full window past the last bar
    assert np.isnan(fb["fwd"].iloc[29])                          # no next open to buy at
    assert fb["fwd"].iloc[:24].notna().all() and fb["label_end"].iloc[0] == days[6]
    # A is still trading at the end of the data: its last windows stay unresolved
    assert f.loc["A", "fwd"].iloc[-6:].isna().all()


def test_changing_future_prices_does_not_change_earlier_scores(market):
    base, _ = _scores(market)
    cut = pd.Timestamp("2014-03-03")
    assert (base["date"] < cut).sum() > 500 and (base["date"] >= cut).any()
    d = dict(market)
    p = market["prices"].copy()
    later = pd.to_datetime(p["date"]) >= cut
    rng = np.random.default_rng(0)
    k = np.exp(np.cumsum(rng.normal(0, 0.03, later.sum())))
    for c in ("open", "high", "low", "close"):
        p.loc[later, c] = p.loc[later, c].to_numpy() * k
    p.loc[later, "volume"] = p.loc[later, "volume"].to_numpy() * rng.uniform(0.2, 5, later.sum())
    p["traded_value"] = p["close"] * p["volume"]
    d["prices"] = p
    moved, _ = _scores(d)
    a = base[base["date"] < cut].set_index(["date", "symbol"])["score"].sort_index()
    b = moved[moved["date"] < cut].set_index(["date", "symbol"])["score"].sort_index()
    pd.testing.assert_series_equal(a, b)
    # sanity: the perturbation does reach later scores
    later_a = base[base["date"] >= cut + pd.DateOffset(months=8)].set_index(["date", "symbol"])["score"]
    later_b = moved.set_index(["date", "symbol"])["score"].reindex(later_a.index)
    assert not np.allclose(later_a.to_numpy(), later_b.to_numpy())


def test_purge_embargo_and_holdout(market):
    out, info = _scores(market)
    td = pd.DatetimeIndex(sorted(pd.to_datetime(market["prices"]["date"]).unique()))
    emb = max(S.embargo_days, mr.HORIZON)
    assert emb == mr.HORIZON and len(info) >= 3
    for f in info:
        assert f.train_last_label_end < f.test_start                   # purge: outcome known before the block
        assert f.train_last_date < f.embargo_cut                       # embargo
        gap = td.searchsorted(f.test_start) - td.searchsorted(f.train_last_date)
        assert gap > mr.HORIZON
        fold = out[out["fold"] == f.k]
        assert fold["date"].min() >= f.test_start and fold["date"].max() <= f.test_end
    h = td[-1] - pd.DateOffset(months=S.holdout_months)
    assert out["date"].max() < h and out["label_end"].max() < h       # the locked holdout is never scored


def test_costs_are_charged_on_turnover():
    days = pd.bdate_range("2024-01-01", periods=130)
    px = pd.DataFrame([{"date": d, "symbol": sy, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}
                       for d in days for sy in ("A", "B")])
    # the top name flips at every monthly rebalance: each one sells all and buys all (a full round trip)
    rows = pd.DataFrame([{"date": d, "symbol": sy, "score": float((i // 21) % 2 == (sy == "A"))}
                         for i, d in enumerate(days) for sy in ("A", "B")])
    s = replace(SETTINGS, rank_n=1, rank_buffer=1.0)
    eq0, _, st0 = mr.book(rows, px, s, cost=0.0)
    assert st0["total_return"] == pytest.approx(0.0, abs=1e-12)
    eq, tr, st = mr.book(rows, px, s, cost=0.004)
    r = st["n_rebalances"]
    assert r >= 5 and st["avg_turnover"] == pytest.approx(1.0, abs=0.01)
    # first buy + final sell = one round trip, each flip = one more
    assert st["total_return"] == pytest.approx((1 - 0.004) ** r - 1, rel=0.02)
    assert len(st["universe_curve"]) == len(eq)


def test_lightgbm_model_fits_and_ranks(market):
    p = mr.build_panel(market, S)
    tr = p.dropna(subset=["y"]).iloc[:3000]
    m = mr.fit_lgbm(tr[mr.X_COLS], tr["y"])
    assert np.isfinite(m.predict(tr[mr.X_COLS].iloc[:10])).all()
