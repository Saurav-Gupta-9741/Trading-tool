"""Kit 4: thin / illiquid stocks and zero-volume days."""
import numpy as np
import pytest

from ce.backtest.engine import build_panel
from ce.data.clean import point_in_time_universe
from kits.scenarios import KIT_SETTINGS, OHLC, clean, market_dates, numeric_inf_cols, raw_market

S = KIT_SETTINGS


@pytest.fixture(scope="module")
def thin():
    raw = raw_market()
    p = raw["prices"]
    # STK007 trades a ten-thousandth of its normal volume every day (a penny-stock-like name)
    p.loc[p["symbol"] == "STK007", "volume"] *= 1e-4
    # STK008 has 40 scattered days with no trades at all: no volume, price stuck at the previous close
    rows = np.flatnonzero((p["symbol"] == "STK008").to_numpy())
    rng = np.random.default_rng(4)
    zero = np.sort(rng.choice(rows[300:-50], 40, replace=False))
    for i in zero:
        p.loc[i, OHLC] = p.at[i - 1, "close"]
        p.loc[i, "volume"] = 0.0
    p["traded_value"] = p["close"] * p["volume"]
    m = clean(raw)
    return {"m": m, "zero_dates": p.loc[zero, "date"].to_numpy(), "panel": build_panel(m, S)}


def test_tiny_traded_value_never_enters_universe(thin):
    u = point_in_time_universe(thin["m"]["prices"], S.universe_size, S.liquidity_window, S.min_history)
    assert not u.loc[u["symbol"] == "STK007", "in_universe"].any()
    # the universe is still full on every day once enough history exists
    full = u[u["date"] >= market_dates(thin["m"])[S.min_history + 5]]
    assert (full.groupby("date")["in_universe"].sum() == S.universe_size).all()


def test_thin_stock_is_never_a_tradeable_row_in_the_panel(thin):
    p = thin["panel"]
    assert not p.loc[p["symbol"] == "STK007", "in_universe"].any()


def test_zero_volume_days_keep_features_finite(thin):
    p = thin["panel"]
    assert numeric_inf_cols(p) == []
    g = p[p["symbol"] == "STK008"]
    z = g[g["date"].isin(thin["zero_dates"])]
    assert len(z) == 40
    assert z["volume_z"].notna().all() and np.isfinite(z["volume_z"]).all()
    # a no-trade day reads as very quiet, not as missing (earlier zero days in the window widen the spread)
    assert (z["volume_z"] < -2).all()
    # labels resolve normally around no-trade days (a quiet day is not a data error)
    assert z["label"].notna().mean() > 0.9
