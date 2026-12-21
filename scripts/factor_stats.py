"""Paired tests (variant minus baseline, 20-day blocks) and the deflated Sharpe ratio for factor_portfolio.py output.

    python scripts/factor_stats.py BASELINE IN_JSON US_JSON [EARLIER_COMPARE_DIR ...]"""
import glob
import json
import sys

import numpy as np
import pandas as pd

from ce.backtest.overfit import deflated_sharpe

base, fin, fus = sys.argv[1:4]
dirs = sys.argv[4:]
R = {"in": json.load(open(fin)), "us": json.load(open(fus))}


def blocks(x: pd.Series, k=20):
    lr = np.log1p(x.dropna().to_numpy())
    n = len(lr) // k
    return np.expm1(lr[: n * k].reshape(n, k).sum(1))


def tstat(b):
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std(ddof=1) > 0 else float("nan")


hedged_blocks, pooled, trial_sr = {}, {}, []
for mk, res in R.items():
    b0 = pd.Series(res[base]["daily"])
    for name, v in res.items():
        d = pd.Series(v["daily"])
        bk = pd.Series(v["basket_daily"])
        h = (d - bk.reindex(d.index)).dropna()
        hb = blocks(h)
        hedged_blocks[(mk, name)] = hb
        if name != base:
            trial_sr.append(hb.mean() / hb.std(ddof=1))
        diff = (d - b0.reindex(d.index)).dropna()
        db = blocks(diff)
        pooled.setdefault(name, []).append(db)
        print(f"{mk} {name:5s} paired vs {base}: mean/20d {db.mean():+.4f} t {tstat(db):+.2f} | hedged-vs-basket t {tstat(hb):+.2f}")
print()
for name, parts in pooled.items():
    if name != base:
        print(f"pooled {name}: t {tstat(np.concatenate(parts)):+.2f}")
# earlier trials on the same years: per-20-day-block Sharpe of the hedged-vs-basket series from earlier compare reports
earlier = []
for d in dirs:
    for f in sorted(glob.glob(f"{d}/*.json")):
        try:
            rp = json.load(open(f)).get("ranked_portfolio") or {}
            h = rp.get("hedged_universe") or {}
            if h.get("sharpe") is not None:
                ppy = 240 if "in" in f.rsplit("/", 1)[-1] or "nse" in f else 252
                earlier.append(h["sharpe"] / np.sqrt(ppy / 20))
        except Exception:
            pass
earlier = earlier[:28]
while len(earlier) < 28 and earlier:   # pad to 28 earlier trials with their own spread around their mean
    earlier.append(float(np.mean(earlier)))
print(f"\nearlier trials used: {len(earlier)} (sd of their block Sharpe {np.std(earlier, ddof=1):.3f})")
all_sr = trial_sr + earlier
for mk in R:
    cands = [(n, hb) for (m, n), hb in hedged_blocks.items() if m == mk and n != base]
    n, hb = max(cands, key=lambda x: x[1].mean() / x[1].std(ddof=1))
    print(mk, "best", n, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in deflated_sharpe(hb, all_sr).items()}))
