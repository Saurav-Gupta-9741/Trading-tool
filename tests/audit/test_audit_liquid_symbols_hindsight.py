"""AUDIT (expected to FAIL; low-moderate severity, NSE bhav_mirror data only): the stock pool drops short-lived
liquid names, i.e. typical blow-ups.

bhav_mirror.liquid_symbols keeps a symbol only if it was in the daily top-`top` by traded value on >= min_days days
over the WHOLE file range (built once, holdout included). point_in_time_universe then ranks only inside that pool.
A stock that was point-in-time top-N for a few weeks (e.g. heavy trading into a collapse and delisting) but never
reached min_days in total is removed from every date, so its last trades are never scored. The docstring's claim
"this pre-filter adds no look-ahead" does not hold for such names.
"""
import numpy as np
import pandas as pd

from ce.data.bhav_mirror import liquid_symbols
from ce.data.clean import point_in_time_universe


def test_point_in_time_eligible_blowup_survives_the_pool_filter():
    n = 300
    d = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for k in range(8):
        rows.append(pd.DataFrame({"date": d, "symbol": f"S{k}", "close": 1.0, "volume": 10.0 + k}))
    v = np.full(281, 5.0)
    v[250:281] = 500.0                                   # very liquid for 31 days, then stops trading (delisted)
    rows.append(pd.DataFrame({"date": d[:281], "symbol": "BLOW", "close": 1.0, "volume": v}))
    raw = pd.concat(rows, ignore_index=True)
    raw["traded_value"] = raw["close"] * raw["volume"]
    t = d[275]
    uni_raw = point_in_time_universe(raw, size=4, window=20, min_history=100)
    assert bool(uni_raw[(uni_raw["date"] == t) & (uni_raw["symbol"] == "BLOW")]["in_universe"].iat[0])  # eligible
    pool = liquid_symbols(raw, top=6, min_days=60)
    kept = raw[raw["symbol"].isin(pool)]
    uni = point_in_time_universe(kept, size=4, window=20, min_history=100)
    assert ((uni["date"] == t) & (uni["symbol"] == "BLOW") & uni["in_universe"]).any(), "BLOW removed by the pool"
