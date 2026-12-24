"""Crypto / FX check of the monthly rank model (reports/crypto_fx_plan.md, pre-declared 24 Dec 2026): model vs
plain 12-1 momentum and the equal-weight basket of the pool, top N, after costs, walk-forward, locked last 12 months
never built. Same steps as scripts/monthly_rank_br.py with the market's own settings. Research only, paper only.
Heavy: run it through the shared queue.

    python scripts/monthly_rank_cfx.py SOURCE TAG OUT_JSON --n 5 --universe 40 --costs 0.004,0.002 --train-years 3

Writes OUT_JSON and reports/mr_<TAG>_oos.parquet (not committed)."""
import argparse
import dataclasses
import json
import time

import numpy as np
import pandas as pd

from ce.backtest.ranked import simulate_ranked
from ce.config import SETTINGS
from ce.data import store
from ce.models import monthly_rank as mr

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("tag")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--universe", type=int, default=40)
ap.add_argument("--costs", default="0.004,0.002", help="round-trip costs; the first is the main one")
ap.add_argument("--train-years", type=int, default=3)
a = ap.parse_args()
src, tag, out = a.source, a.tag, a.out
COSTS = [float(c) for c in a.costs.split(",")]
S = dataclasses.replace(SETTINGS, universe_size=a.universe, rank_n=a.n, train_years_min=a.train_years,
                        holdout_months=12)
assert S.holdout_months == 12
members_file = ""
changes_file = ""
t0 = time.time()
data = store.load(src)
prices, index = data["prices"], data.get("index")
members = None
if members_file:
    from ce.data.members import load_members
    members = load_members(members_file, changes_file or None)
panel = mr.build_panel(data, S, members=members)
print(f"[{tag}] panel {panel.shape} names/day {panel.groupby('date').size().median():.0f} ({time.time() - t0:.0f}s)",
      flush=True)
models = []


def fit(X, y):
    models.append(mr.fit_lgbm(X, y, seed=S.seed))
    return models[-1]


oos, info = mr.walk_forward_scores(panel, prices["date"].unique(), S, fit=fit)
oos.to_parquet(f"{S.reports_dir}/mr_{tag}_oos.parquet")
print(f"[{tag}] oos {oos.shape} {oos['date'].min().date()}..{oos['date'].max().date()} folds {len(info)} "
      f"({time.time() - t0:.0f}s)", flush=True)

lo, hi = oos["date"].min(), oos["date"].max()
oos_w = oos.copy()
ic = {"model": mr.rank_ic(oos_w, "score"), "momentum_12_1": mr.rank_ic(oos_w, "mom_12_1")}


def daily(eq):
    return {str(d.date()): float(v) for d, v in eq.pct_change().dropna().items()}


def summary(eq, st, keep_daily):
    u = st["universe_eq"]
    r = {"cagr": st["cagr"], "max_dd": st["max_dd"], "turnover": st["avg_turnover"],
         "names_replaced": st["avg_names_replaced"], "rebalances": st["n_rebalances"],
         "start": st["start"], "end": st["end"], "basket_cagr": u["cagr"], "basket_max_dd": u["max_dd"],
         "vs_basket": st["hedged_universe"], "index": st["index"], "excess_vs_index": st["excess_cagr_vs_index"],
         "vs_index": st["hedged_index"], "beta": st.get("beta"), "alpha_per_year": st.get("alpha_per_year"),
         "alpha_t": st.get("alpha_t")}
    if keep_daily:
        r["daily"], r["basket_daily"] = daily(eq), daily(st["universe_curve"])
    return r


books = {}
for cost in COSTS:
    key = f"cost_{cost}"
    books[key] = {}
    for name, fn in (("model", lambda: mr.book(oos_w, prices, S, score="score", cost=cost, index=index, n=a.n)),
                     ("momentum_12_1", lambda: mr.book(oos_w, prices, S, score="mom_12_1", cost=cost, index=index, n=a.n))):
        eq, _, st = fn()
        books[key][name] = summary(eq, st, cost == COSTS[0])
        b = books[key][name]
        print(f"[{tag}] {key} {name:14s} cagr {b['cagr']:.3f} dd {b['max_dd']:.3f} basket {b['basket_cagr']:.3f} "
              f"vsB {b['vs_basket']['cagr']:.3f} (t {b['vs_basket']['t']:.2f}) "
              f"vsIdx {b['excess_vs_index'] if b['excess_vs_index'] is None else round(b['excess_vs_index'], 3)} "
              f"turn {b['turnover']:.2f}", flush=True)


def blocks(x: pd.Series, k=20):
    lr = np.log1p(x.dropna().to_numpy())
    n = len(lr) // k
    return np.expm1(lr[: n * k].reshape(n, k).sum(1))


def tstat(b):
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std(ddof=1) > 0 else None


main = f"cost_{COSTS[0]}"
m = pd.Series(books[main]["model"]["daily"])
paired = {}
for base, ser in (("momentum_12_1", books[main]["momentum_12_1"]["daily"]), ("basket", books[main]["model"]["basket_daily"])):
    d = (m - pd.Series(ser).reindex(m.index)).dropna()
    bl = blocks(d)
    paired[base] = {"mean_per_20d": float(bl.mean()), "t": tstat(bl), "blocks": int(len(bl))}
imp = pd.Series(models[-1].booster_.feature_importance("gain"), index=mr.X_COLS).sort_values(ascending=False)
bm = books[main]
passed = bool(bm["model"]["cagr"] > bm["momentum_12_1"]["cagr"] and bm["model"]["cagr"] > bm["model"]["basket_cagr"]
              and (bm["model"]["vs_basket"].get("t") or 0) > 2)
res = {"source": src, "tag": tag, "plan": "reports/crypto_fx_plan.md", "pass": passed,
       "settings": {"n": a.n, "universe": a.universe, "costs": COSTS, "train_years_min": a.train_years,
                    "holdout_months": S.holdout_months, "test_months": S.test_months}, "members_file": bool(members_file),
       "window": [str(lo.date()), str(hi.date())], "folds": len(info),
       "fold_info": [{"k": f.k, "test_start": str(f.test_start.date()), "test_end": str(f.test_end.date()),
                      "n_train": f.n_train, "train_last_label_end": str(f.train_last_label_end.date()),
                      "embargo_cut": str(f.embargo_cut.date())} for f in info],
       "names_per_day": {"model_rows": float(oos_w.groupby("date").size().median())},
       "rank_ic": ic, "books": books, "paired_vs_baselines": paired,
       "importance_last_fold": {k: round(float(v / imp.sum()), 4) for k, v in imp.head(12).items()},
       "params": mr.PARAMS, "horizon": mr.HORIZON, "sample_every": mr.SAMPLE_EVERY,
       "seconds": round(time.time() - t0)}
json.dump(res, open(out, "w"), indent=1, default=str)
print(f"[{tag}] IC {json.dumps(ic)}\n[{tag}] paired {json.dumps(paired)}\n[{tag}] done ({time.time() - t0:.0f}s)")
