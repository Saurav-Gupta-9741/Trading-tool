"""Kit: new listings with fewer bars than the feature lookbacks (IPO weeks ago, a one-day listing, a stock listed and
gone within days). Nothing may crash, no feature may be filled in with a made-up value, and a stock with too little
history must never reach the candidate set (``engine.run`` keeps only in-universe rows), however liquid it is."""
import numpy as np
import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from kits.scenarios import KIT_SETTINGS, bars, clean, market_dates, numeric_inf_cols, raw_market

S = KIT_SETTINGS
NEW = {"IPO30": 30, "IPO5": 5, "ONEDAY": 1}       # listed this many market days before the data ends
BRIEF_AT, BRIEF_N = 400, 8                        # listed and gone again within days, mid-sample
LATE_AT = 300                                     # an older listing that reaches full history inside the sample
LONG_LOOKBACK = ["ret_60", "ret_120", "vol_ratio", "dist_ma50", "dist_ma200", "dist_hi252", "volume_z", "mom_12_1"]


def _listing(dates, sym, seed):
    """Lists with a 33% first-day pop (open 150, close 200) and trades ten times the volume of any synthetic name."""
    rng = np.random.default_rng(seed)
    c = 200 * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))
    c[0] = 200.0
    o = np.r_[150.0, c[:-1] * np.exp(rng.normal(0, 0.005, len(dates) - 1))]
    b = bars(c, o, np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99, symbol=sym, volume=5e8)
    b["date"] = dates.to_numpy()
    b["volume"] = 5e8 * np.exp(rng.normal(0, 0.3, len(dates)))
    b["traded_value"] = b["close"] * b["volume"]
    b["delivery_pct"] = 0.4
    return b


@pytest.fixture(scope="module")
def kit():
    m = clean(raw_market())
    d = market_dates(m)
    extra = [_listing(d[-n:], s, i) for i, (s, n) in enumerate(NEW.items())]
    extra.append(_listing(d[BRIEF_AT:BRIEF_AT + BRIEF_N], "BRIEF", 7))
    extra.append(_listing(d[LATE_AT:], "LATE", 8))
    m = dict(m, prices=pd.concat([m["prices"], *extra], ignore_index=True))
    return {"panel": build_panel(m, S), "d": d}


def _sym(P, s):
    return P[P["symbol"] == s].sort_values("date").reset_index(drop=True)


def test_panel_builds_and_has_no_infinities(kit):
    P = kit["panel"]
    for s, n in {**NEW, "BRIEF": BRIEF_N}.items():
        assert len(_sym(P, s)) == n, s
    assert numeric_inf_cols(P) == []


def test_short_history_features_stay_missing_not_filled(kit):
    P = kit["panel"]
    for s in [*NEW, "BRIEF"]:
        g = _sym(P, s)
        for c in LONG_LOOKBACK:
            assert g[c].isna().all(), (s, c)
        assert g[["ret_60_xr", "dist_ma200_xr", "mom_12_1_rank"]].isna().all().all(), s
        assert np.isnan(g["gap_1"].iloc[0]) and np.isnan(g["ret_1"].iloc[0])   # no previous close on listing day
        assert g["atr"].iloc[: S.atr_window - 1].isna().all()


def test_short_listings_get_no_labels_and_never_enter_the_universe(kit):
    P = kit["panel"]
    for s in [*NEW, "BRIEF"]:
        g = _sym(P, s)
        assert g["label"].isna().all() and g["r_mult"].isna().all(), s
        assert not g["in_universe"].any(), s


def test_liquid_new_listing_waits_for_full_history_before_the_universe(kit):
    g = _sym(kit["panel"], "LATE")
    first = int(np.flatnonzero(g["in_universe"].to_numpy())[0])
    assert first >= max(S.min_history, S.liquidity_window) - 1     # ten times the volume of anyone, still waits
    assert g["in_universe"].iloc[first:].mean() > 0.9
    # once in, a candidate row has the features a model needs (a 120-bar listing still lacks 200/252-day ones)
    row = g.iloc[first]
    for c in ("atr", "ret_20", "ret_60", "vol_20", "volume_z", "label"):
        assert np.isfinite(row[c]), c
