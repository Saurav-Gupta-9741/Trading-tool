"""Walk-forward test of SEC fundamentals in the monthly rank model, US point-in-time members
(pre-declared: reports/sec_fund_plan.md). Research only, paper only. Heavy: run it through the shared queue.

    python scripts/sec_fund_rank.py SNAPS_PARQUET OUT_JSON MEMBERS_CSV CHANGES_CSV [EARLIER_COMPARE_DIR]

On one panel and one set of out-of-sample rows: the plain model (X_COLS), the plain model + five SEC factors
(X_COLS_FUND) and 12-1 momentum, each as a monthly top-10 book at 0.4% and 0.3% round-trip cost."""
import glob
import json
import sys
import time

import numpy as np
import pandas as pd

from ce.backtest.overfit import deflated_sharpe
from ce.config import SETTINGS as S
from ce.data import store
from ce.data.members import load_members
from ce.models import monthly_rank as mr

snaps_path, out, members_file, changes_file = sys.argv[1:5]
compare_dir = sys.argv[5] if len(sys.argv) > 5 else ""
t0 = time.time()
data = store.load("world_us")
prices, index = data["prices"], data.get("index")
members = load_members(members_file, changes_file)
panel = mr.build_panel(data, S, members=members)
panel = mr.add_fundamentals(panel, pd.read_parquet(snaps_path), prices)
print(f"[sec] panel {panel.shape} ({time.time() - t0:.0f}s)", flush=True)

oos, info, last = {}, {}, {}
for name, cols in (("plain", mr.X_COLS), ("fund", mr.X_COLS_FUND)):
    models = []

    def fit(X, y, _m=models):
        _m.append(mr.fit_lgbm(X, y, seed=S.seed))
        return _m[-1]

    oos[name], info[name] = mr.walk_forward_scores(panel, prices["date"].unique(), S, fit=fit, x_cols=cols)
    last[name] = pd.Series(models[-1].booster_.feature_importance("gain"), index=cols)
    print(f"[sec] {name} oos {oos[name].shape} folds {len(info[name])} ({time.time() - t0:.0f}s)", flush=True)

rows = oos["plain"].rename(columns={"score": "score_plain"}).merge(
    oos["fund"][["date", "symbol", "score"]].rename(columns={"score": "score_fund"}), on=["date", "symbol"],
    how="inner").merge(panel[["date", "symbol"] + mr.FUND], on=["date", "symbol"], how="left")
rows.to_parquet(f"{S.reports_dir}/sec_fund_oos.parquet")
assert len(rows) == len(oos["plain"]) == len(oos["fund"])

ic = {"fund_model": mr.rank_ic(rows, "score_fund"), "plain_model": mr.rank_ic(rows, "score_plain"),
      "momentum_12_1": mr.rank_ic(rows, "mom_12_1")}
for c in mr.FUND:
    ic[f"factor_{c}"] = mr.rank_ic(rows, c)
yr = rows["date"].dt.year
coverage = {"names": int(rows["symbol"].nunique()),
            "names_with_any_factor": int(rows.loc[rows[mr.FUND].notna().any(axis=1), "symbol"].nunique()),
            "share_rows_by_year": {int(y): {c: round(float(g[c].notna().mean()), 3) for c in mr.FUND}
                                   for y, g in rows.groupby(yr)}}


def daily(eq):
    return eq.pct_change().dropna()


def blocks(x: pd.Series, k=20):
    lr = np.log1p(x.dropna().to_numpy())
    n = len(lr) // k
    return np.expm1(lr[: n * k].reshape(n, k).sum(1))


def tstat(b):
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std(ddof=1) > 0 else None


books, dly, hedged_blocks = {}, {}, {}
for cost in (0.004, 0.003):
    key = f"cost_{cost}"
    books[key] = {}
    for name, score in (("fund_model", "score_fund"), ("plain_model", "score_plain"), ("momentum_12_1", "mom_12_1")):
        eq, _, st = mr.book(rows, prices, S, score=score, cost=cost, index=index)
        u = st["universe_eq"]
        books[key][name] = {"cagr": st["cagr"], "max_dd": st["max_dd"], "turnover": st["avg_turnover"],
                            "basket_cagr": u["cagr"], "vs_basket": st["hedged_universe"],
                            "excess_vs_index": st["excess_cagr_vs_index"], "start": st["start"], "end": st["end"]}
        if cost == 0.004:
            dly[name] = daily(eq)
            b = daily(st["universe_curve"])
            hedged_blocks[name] = blocks((dly[name] - b.reindex(dly[name].index)).dropna())
        b = books[key][name]
        print(f"[sec] {key} {name:14s} cagr {b['cagr']:.3f} dd {b['max_dd']:.3f} basket {b['basket_cagr']:.3f} "
              f"vsB {b['vs_basket']['cagr']:.3f} (t {b['vs_basket']['t']:.2f}) turn {b['turnover']:.2f}", flush=True)

paired = {}
for base in ("plain_model", "momentum_12_1"):
    d = (dly["fund_model"] - dly[base].reindex(dly["fund_model"].index)).dropna()
    bl = blocks(d)
    paired[base] = {"mean_per_20d": float(bl.mean()), "t": tstat(bl), "blocks": int(len(bl))}

earlier = []
for f in sorted(glob.glob(f"{compare_dir}/*.json")) if compare_dir else []:
    if f.rsplit("/", 1)[-1].startswith("mr_"):
        continue
    try:
        h = (json.load(open(f)).get("ranked_portfolio") or {}).get("hedged_universe") or {}
    except Exception:  # noqa: BLE001
        continue
    if h.get("sharpe") is not None:
        earlier.append(h["sharpe"] / np.sqrt((240 if ("_in" in f or "nse" in f) else 252) / 20))
this_round = [b.mean() / b.std(ddof=1) for b in hedged_blocks.values()]
dsr = deflated_sharpe(hedged_blocks["fund_model"], earlier + this_round)

b4 = books["cost_0.004"]
f_mn = b4["fund_model"]["vs_basket"]
passed = bool(f_mn["cagr"] > b4["plain_model"]["vs_basket"]["cagr"]
              and f_mn["cagr"] > b4["momentum_12_1"]["vs_basket"]["cagr"] and (f_mn["t"] or 0) > 2)
res = {"plan": "reports/sec_fund_plan.md", "window": [str(rows["date"].min().date()), str(rows["date"].max().date())],
       "folds": len(info["fund"]), "names_per_day": float(rows.groupby("date").size().median()),
       "coverage": coverage, "rank_ic": ic, "books": books, "paired_fund_minus": paired, "deflated_sharpe": dsr,
       "importance_last_fold_fund": {k: round(float(v / last["fund"].sum()), 4)
                                     for k, v in last["fund"].sort_values(ascending=False).head(12).items()},
       "passed": passed, "seconds": round(time.time() - t0)}
json.dump(res, open(out, "w"), indent=1, default=str)
print(f"[sec] IC {json.dumps(ic)}\n[sec] paired {json.dumps(paired)}\n[sec] dsr {dsr}\n[sec] passed {passed} "
      f"({time.time() - t0:.0f}s)")
