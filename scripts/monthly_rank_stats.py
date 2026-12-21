"""Pooled market-neutral t and deflated Sharpe for the monthly rank model (light: reads monthly_rank.py output).

    python scripts/monthly_rank_stats.py IN_JSON US_JSON EARLIER_COMPARE_DIR [...]

Trials counted for the deflated Sharpe: every earlier ranked-book version in the compare reports (hedged-vs-basket
Sharpe), plus this round's model and 12-1 momentum books in each market."""
import glob
import json
import sys

import numpy as np
import pandas as pd

from ce.backtest.overfit import deflated_sharpe

fin, fus, *dirs = sys.argv[1:]
R = {"in": json.load(open(fin)), "us": json.load(open(fus))}


def blocks(x: pd.Series, k=20):
    lr = np.log1p(x.dropna().to_numpy())
    n = len(lr) // k
    return np.expm1(lr[: n * k].reshape(n, k).sum(1))


def tstat(b):
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b)))


hb = {}
for mk, r in R.items():
    for name in ("model", "momentum_12_1", "default_book"):
        bk = r["books"]["cost_0.004"][name]
        d, b = pd.Series(bk["daily"]), pd.Series(bk["basket_daily"])
        hb[mk, name] = blocks((d - b.reindex(d.index)).dropna())
pooled = {n: tstat(np.concatenate([hb["in", n], hb["us", n]])) for n in ("model", "momentum_12_1", "default_book")}
earlier = []
for d in dirs:
    for f in sorted(glob.glob(f"{d}/*.json")):
        if f.rsplit("/", 1)[-1].startswith("mr_"):
            continue
        try:
            h = (json.load(open(f)).get("ranked_portfolio") or {}).get("hedged_universe") or {}
        except Exception:
            continue
        if h.get("sharpe") is not None:
            ppy = 240 if ("_in" in f or "nse" in f) else 252
            earlier.append(h["sharpe"] / np.sqrt(ppy / 20))
this_round = [hb[k].mean() / hb[k].std(ddof=1) for k in hb if k[1] != "default_book"]
trials = earlier + this_round
out = {"pooled_t_vs_basket": pooled, "earlier_trials": len(earlier),
       "deflated_sharpe": {mk: deflated_sharpe(hb[mk, "model"], trials) for mk in R},
       "deflated_sharpe_pooled": deflated_sharpe(np.concatenate([hb["in", "model"], hb["us", "model"]]), trials)}
print(json.dumps(out, indent=1, default=float))
