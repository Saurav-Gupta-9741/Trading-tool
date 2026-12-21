"""Ranked-portfolio test of rank_blend variants on existing out-of-sample rows (research only, 1 thread).

    python scripts/factor_portfolio.py SOURCE OOS_PARQUET OUT_JSON name=blend [name=blend ...]

Saves per-variant stats and the 20-day block returns of the portfolio and of its basket-hedged series, so paired tests
and the deflated Sharpe ratio can be computed afterwards."""
import json
import sys

import numpy as np
import pandas as pd

import ce.backtest.ranked as rk
from ce.backtest.ranked import simulate_ranked
from ce.config import SETTINGS
from ce.data import store
from ce.features.factors import add_price_factors

src, oos_path, out = sys.argv[1:4]
data = store.load(src)
cols = ["date", "symbol", "fwd_mid", "mom_12_1", "ret_20", "dist_hi252", "label_end", "idx_above_ma200"]
oos = pd.read_parquet(oos_path, columns=cols)
oos = add_price_factors(oos, data["prices"], data.get("index"))
res = {}
_seen = {}
_orig = rk.hedged


def _spy(eq, bench, *a, **k):  # keep the basket curve the beta-1 hedge is computed against
    if k.get("fixed_beta") == 1.0:
        _seen["basket"] = bench
    return _orig(eq, bench, *a, **k)


rk.hedged = _spy
for spec in sys.argv[4:]:
    name, blend = spec.split("=", 1)
    eq, _, st = simulate_ranked(oos, data["prices"], SETTINGS, score="fwd_mid", blend=blend, index=data.get("index"))
    res[name] = {"blend": blend, "cagr": st["cagr"], "max_dd": st["max_dd"], "turnover": st["avg_turnover"],
                 "basket_cagr": st["universe_eq"]["cagr"], "basket_max_dd": st["universe_eq"]["max_dd"],
                 "vs_basket": st["hedged_universe"], "vs_index": st["hedged_index"], "beta": st.get("beta"),
                 "daily": {str(d.date()): float(v) for d, v in eq.pct_change().dropna().items()},
                 "basket_daily": {str(d.date()): float(v) for d, v in _seen["basket"].pct_change().dropna().items()}}
    h = st["hedged_universe"]
    print(f"{name:10s} {blend:28s} cagr {st['cagr']:.3f} dd {st['max_dd']:.3f} basket {st['universe_eq']['cagr']:.3f} "
          f"vsB {h['cagr']:.3f} t {h['t']:.2f} beta {st.get('beta') or float('nan'):.2f} turn {st['avg_turnover']:.2f}", flush=True)
json.dump(res, open(out, "w"))
