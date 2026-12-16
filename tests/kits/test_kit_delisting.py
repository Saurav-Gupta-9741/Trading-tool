"""Kit 2: a stock collapses and stops trading while the market goes on (delisting, suspension for good).

Its open trades must be scored at the last price (no survivorship bias), while a stock that is merely at the end of
the data keeps its last ``horizon`` decisions unresolved.
"""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from ce.features.technical import atr
from ce.labels.triple_barrier import label_panel
from kits.scenarios import KIT_SETTINGS, bars, clean, collapse_and_delist, market_dates, raw_market

H = 20


def _walk(n, seed, start=100.0):
    rng = np.random.default_rng(seed)
    c = start * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[start, c[:-1]]
    return c, o, np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996


def _labels(frames):
    prices = pd.concat(frames, ignore_index=True)
    feats = pd.concat([pd.DataFrame({"symbol": g["symbol"], "date": g["date"], "atr": atr(g, 14)})
                       for g in frames], ignore_index=True)
    return label_panel(prices, feats, H, 2.0, 1.0, 0.004)


@pytest.fixture(scope="module")
def toy():
    n = 160
    alive = bars(*_walk(n, 1), symbol="ALIVE")
    c, o, h, lo = _walk(100, 2)
    fall = np.exp(np.cumsum(np.r_[np.zeros(90), np.full(10, np.log(0.92))]))  # -8% a day for the last 10 days
    gone = bars(c * fall, o * fall, h * fall, lo * fall, symbol="GONE")
    c3, o3, h3, l3 = _walk(n - 5, 3)
    late = bars(c3, o3, h3, l3, symbol="LATE")  # last print 5 days before the data ends: could be a feed gap
    return _labels([alive, gone, late])


def test_delisted_after_collapse_trades_are_scored_as_losses(toy):
    g = toy[toy["symbol"] == "GONE"].reset_index(drop=True)
    tail = g.iloc[len(g) - H: len(g) - 1]          # decisions whose 20-day window runs past the last print
    assert tail["label"].notna().all(), "trades into a delisting must be closed at the last price, not left NaN"
    collapse = g.iloc[89:98]                         # decisions made during the fall (2+ days still to go)
    assert (collapse["label"] == 0).all()
    assert (collapse["ret_net"] < 0).all()
    assert collapse["exit_date"].max() <= g["date"].iloc[-1]
    assert np.isnan(g["label"].iloc[-1])            # the very last print has no next open to enter at


def test_stock_still_trading_keeps_last_horizon_unresolved(toy):
    a = toy[toy["symbol"] == "ALIVE"].reset_index(drop=True)
    assert a["label"].iloc[-H:].isna().all()
    assert a["label"].iloc[14:-H].notna().all()     # everything with ATR and a full window is resolved


def test_stock_that_stopped_only_days_before_the_end_is_not_assumed_delisted(toy):
    late = toy[toy["symbol"] == "LATE"].reset_index(drop=True)
    assert late["label"].iloc[-H:].isna().all()


def test_delisting_inside_full_pipeline_scores_the_crash():
    m = clean(raw_market())
    d = market_dates(m)
    last = d[500]
    m = collapse_and_delist(m, "STK005", last, days=10, total=0.6)
    panel = build_panel(m, KIT_SETTINGS)
    g = panel[panel["symbol"] == "STK005"].sort_values("date")
    assert g["date"].max() == last and panel["date"].max() > last  # market goes on without it
    window = g[g["date"] >= d[490]].iloc[:-2]  # decisions with at least two falling days still ahead
    assert len(window) >= 8
    assert window["label"].notna().all()
    assert (window["label"] == 0).all() and (window["ret_net"] < 0).all()
