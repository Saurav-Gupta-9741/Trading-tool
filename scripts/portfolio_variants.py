"""Run the six pre-declared portfolio-rule variants (reports/sig_portfolio_plan.md) on existing OOS rows."""
import json, sys
import numpy as np, pandas as pd
from ce.config import SETTINGS
from ce.data import store
from ce.backtest.ranked import simulate_ranked
from ce.backtest.overfit import block_returns

market, oos_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
data = store.load(market)
oos = pd.read_parquet(oos_path, columns=["date", "symbol", "fwd_mid", "mom_12_1", "vol_20", "sector", "idx_above_ma200"])
VARIANTS = {"base": {}, "slow40": {"every": 40}, "hold50": {"buffer": 5.0}, "mom_blend": {"blend": "mom_12_1"},
            "inv_vol": {"weight": "inv_vol"}, "sector_cap": {"sector_cap": 3}, "regime_learned": {"regime": "learned"}}
res = {}
baskets = {}
for name, kw in VARIANTS.items():
    kw = {"score": "fwd_mid", "blend": "", **kw}  # every variant changes one thing from the score-alone base
    eq, _, st = simulate_ranked(oos, data["prices"], SETTINGS, index=data.get("index"), **kw)
    br = block_returns(eq)
    every = kw.get("every", SETTINGS.rank_every)
    if every not in baskets:  # same equal-weight basket the engine compares against: every eligible name
        baskets[every] = simulate_ranked(oos, data["prices"], SETTINGS, score="fwd_mid", blend="", n=100000, buffer=1.0, every=every)[0]
    ub = baskets[every].reindex(eq.index).ffill()
    hr = (eq.pct_change() - ub.pct_change()).dropna()  # daily return over the basket (beta 1), as hedged_universe
    xb = np.log1p(hr).groupby(np.arange(len(hr)) // 20).sum().to_numpy()
    u, h = st["hedged_universe"] or {}, st["hedged_index"] or {}
    res[name] = {"cagr": st["cagr"], "max_dd": st["max_dd"], "turnover": st["avg_turnover"],
                 "basket_cagr": st["universe_eq"]["cagr"], "vs_basket": u.get("cagr"), "vs_basket_t": u.get("t"),
                 "vs_index": h.get("cagr"), "vs_index_t": h.get("t"), "risk_off": st["risk_off_rebalances"],
                 "sharpe_block": float(br.mean() / br.std(ddof=1)), "blocks": br.tolist(), "xb": xb.tolist(), "sharpe_xb": float(xb.mean() / xb.std(ddof=1)),
                 "start": st["start"], "end": st["end"]}
    r = res[name]
    print(f"{market} {name:15s} cagr {r['cagr']:+.3f} dd {r['max_dd']:+.2f} turn {r['turnover']:.2f} | vs basket "
          f"{r['vs_basket']:+.3f} t {r['vs_basket_t']:.2f} | vs index {r['vs_index']:+.3f} t {r['vs_index_t']:.2f} "
          f"| risk-off {r['risk_off']}", flush=True)
json.dump(res, open(out, "w"))
