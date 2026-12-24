"""Walk-forward test of FinBERT headline sentiment (FNSPID) in the monthly rank model, US point-in-time members
(pre-declared: reports/new_info_plan.md). Research only, paper only. Heavy: run it through the shared queue.

    python scripts/news_rank.py SCORED_PARQUET OUT_JSON MEMBERS_CSV CHANGES_CSV [IDEAS_TRIED]

On one panel: the plain model (X_COLS) and the plain model + three news features, each as a monthly top-10 book at
0.4% and 0.3% round-trip cost, judged inside the pre-declared news-coverage window only."""
import json
import sys
import time

import numpy as np
import pandas as pd

from ce.autopilot.models import pass_bar
from ce.config import SETTINGS as S
from ce.data import store
from ce.data.members import load_members
from ce.data.news_fnspid import NEWS, add_news
from ce.models import monthly_rank as mr

scored_path, out, members_file, changes_file = sys.argv[1:5]
ideas = int(sys.argv[5]) if len(sys.argv) > 5 else 58
X_NEWS = mr.X_COLS + [f"{c}_r" for c in NEWS]
t0 = time.time()
data = store.load("world_us")
prices, index = data["prices"], data.get("index")
panel = mr.build_panel(data, S, members=load_members(members_file, changes_file))
panel = add_news(panel, pd.read_parquet(scored_path))
print(f"[news] panel {panel.shape} ({time.time() - t0:.0f}s)", flush=True)

oos, info, last = {}, {}, {}
for name, cols in (("plain", mr.X_COLS), ("news", X_NEWS)):
    models = []

    def fit(X, y, _m=models):
        _m.append(mr.fit_lgbm(X, y, seed=S.seed))
        return _m[-1]

    oos[name], info[name] = mr.walk_forward_scores(panel, prices["date"].unique(), S, fit=fit, x_cols=cols)
    last[name] = pd.Series(models[-1].booster_.feature_importance("gain"), index=cols)
    print(f"[news] {name} oos {oos[name].shape} folds {len(info[name])} ({time.time() - t0:.0f}s)", flush=True)

rows = oos["plain"].rename(columns={"score": "score_plain"}).merge(
    oos["news"][["date", "symbol", "score"]].rename(columns={"score": "score_news"}), on=["date", "symbol"],
    how="inner").merge(panel[["date", "symbol"] + NEWS], on=["date", "symbol"], how="left")
assert len(rows) == len(oos["plain"]) == len(oos["news"])

# Pre-declared evaluation window: up to the last calendar month with >= 50% of rows having ncount_30 > 0.
mon = rows["date"].dt.to_period("M")
cov = (rows["ncount_30"].fillna(0) > 0).groupby(mon).mean()
ok_months = cov[cov >= 0.5]
win_end = ok_months.index.max().to_timestamp(how="end") if len(ok_months) else rows["date"].min()
inside = rows[rows["date"] <= win_end].copy()
after = rows[rows["date"] > win_end].copy()

ic = {"news_model": mr.rank_ic(inside, "score_news"), "plain_model": mr.rank_ic(inside, "score_plain")}
for c in NEWS:
    ic[f"feature_{c}"] = mr.rank_ic(inside, c)
coverage = {"names": int(inside["symbol"].nunique()),
            "share_rows_with_news_30d_by_year": {int(y): round(float(v), 3) for y, v in
                                                 (rows["ncount_30"].fillna(0) > 0).groupby(rows["date"].dt.year).mean().items()}}


def daily(eq):
    return eq.pct_change().dropna()


def blocks(x: pd.Series, k=20):
    lr = np.log1p(x.dropna().to_numpy())
    n = len(lr) // k
    return np.expm1(lr[: n * k].reshape(n, k).sum(1))


def tstat(b):
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std(ddof=1) > 0 else None


def run_books(rw, costs=(0.004, 0.003)):
    res, dly, hb = {}, {}, {}
    for cost in costs:
        key = f"cost_{cost}"
        res[key] = {}
        for name, score in (("news_model", "score_news"), ("plain_model", "score_plain")):
            eq, _, st = mr.book(rw, prices, S, score=score, cost=cost, index=index)
            u = st["universe_eq"]
            res[key][name] = {"cagr": st["cagr"], "max_dd": st["max_dd"], "turnover": st["avg_turnover"],
                              "basket_cagr": u["cagr"], "vs_basket": st["hedged_universe"],
                              "excess_vs_index": st["excess_cagr_vs_index"], "start": st["start"], "end": st["end"]}
            if cost == 0.004:
                dly[name] = daily(eq)
                b = daily(st["universe_curve"])
                hb[name] = blocks((dly[name] - b.reindex(dly[name].index)).dropna())
            r = res[key][name]
            print(f"[news] {key} {name:12s} cagr {r['cagr']:.3f} dd {r['max_dd']:.3f} basket {r['basket_cagr']:.3f} "
                  f"vsB {r['vs_basket']['cagr']:.3f} (t {r['vs_basket']['t']:.2f}) turn {r['turnover']:.2f}", flush=True)
    return res, dly, hb


books, dly, hb = run_books(inside)
d = (dly["news_model"] - dly["plain_model"].reindex(dly["news_model"].index)).dropna()
bl = blocks(d)
paired = {"mean_per_20d": float(bl.mean()), "t": tstat(bl), "blocks": int(len(bl))}
bar = pass_bar(hb["news_model"], ideas)
after_books = run_books(after, costs=(0.004,))[0] if after["date"].nunique() > 60 else None

b4 = books["cost_0.004"]
n_mn = b4["news_model"]["vs_basket"]
passed = bool(n_mn["cagr"] > b4["plain_model"]["vs_basket"]["cagr"] and (n_mn["t"] or 0) > 2 and bar["ok"])
res = {"plan": "reports/new_info_plan.md", "oos_window": [str(rows["date"].min().date()), str(rows["date"].max().date())],
       "eval_window": [str(inside["date"].min().date()), str(inside["date"].max().date())],
       "news_coverage_by_month_min_in_window": float(cov[cov.index <= win_end.to_period("M")].min()),
       "folds": len(info["news"]), "names_per_day": float(rows.groupby("date").size().median()),
       "coverage": coverage, "rank_ic": ic, "books": books, "paired_news_minus_plain": paired,
       "pass_bar_at_ideas": bar, "news_gone_books": after_books,
       "importance_last_fold_news": {k: round(float(v / last["news"].sum()), 4)
                                     for k, v in last["news"].sort_values(ascending=False).head(12).items()},
       "passed": passed, "seconds": round(time.time() - t0)}
json.dump(res, open(out, "w"), indent=1, default=str)
print(f"[news] window {res['eval_window']}\n[news] IC {json.dumps(ic)}\n[news] paired {json.dumps(paired)}\n"
      f"[news] bar {bar}\n[news] passed {passed} ({time.time() - t0:.0f}s)")
