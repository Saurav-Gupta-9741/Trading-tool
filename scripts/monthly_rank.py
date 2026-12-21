"""Walk-forward run of the monthly cross-sectional rank model against the two pre-declared baselines
(reports/monthly_rank_plan.md). Research only, paper only. Heavy: run it through the shared queue.

    python scripts/monthly_rank.py SOURCE TAG DEFAULT_OOS_PARQUET OUT_JSON [MEMBERS_CSV [CHANGES_CSV]]

Writes OUT_JSON (stats, 20-day-block inputs) and reports/mr_<TAG>_oos.parquet (not committed)."""
import json
import sys
import time

import numpy as np
import pandas as pd

from ce.backtest.ranked import simulate_ranked
from ce.config import SETTINGS as S
from ce.data import store
from ce.models import monthly_rank as mr

src, tag, dft_path, out = sys.argv[1:5]
members_file = sys.argv[5] if len(sys.argv) > 5 else ""
changes_file = sys.argv[6] if len(sys.argv) > 6 else ""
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

dft = pd.read_parquet(dft_path, columns=["date", "symbol", "fwd_mid", "mom_12_1", "label_end", "idx_above_ma200"])
dft["date"] = pd.to_datetime(dft["date"])
lo, hi = max(oos["date"].min(), dft["date"].min()), min(oos["date"].max(), dft["date"].max())
oos_w = oos[(oos["date"] >= lo) & (oos["date"] <= hi)].copy()
dft_w = dft[(dft["date"] >= lo) & (dft["date"] <= hi)].copy()

# rank IC on every 21st trading day; the default book's ranking = average percentile of fwd_mid and mom_12_1
g = dft_w.groupby("date")
dft_w["_default"] = (g["fwd_mid"].rank(pct=True) + g["mom_12_1"].rank(pct=True)) / 2
ic_rows = oos_w.merge(dft_w[["date", "symbol", "_default"]], on=["date", "symbol"], how="left")
ic = {"model": mr.rank_ic(oos_w, "score"), "momentum_12_1": mr.rank_ic(oos_w, "mom_12_1"),
      "default_book": mr.rank_ic(ic_rows, "_default")}
ic["overlap_rows_default"] = float(ic_rows["_default"].notna().mean())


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
for cost in (0.004, 0.003):
    key = f"cost_{cost}"
    books[key] = {}
    for name, fn in (("model", lambda: mr.book(oos_w, prices, S, score="score", cost=cost, index=index)),
                     ("momentum_12_1", lambda: mr.book(oos_w, prices, S, score="mom_12_1", cost=cost, index=index)),
                     ("default_book", lambda: simulate_ranked(dft_w, prices, S, cost=cost, index=index,
                                                              keep_basket=True))):
        eq, _, st = fn()
        books[key][name] = summary(eq, st, cost == 0.004)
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


m = pd.Series(books["cost_0.004"]["model"]["daily"])
paired = {}
for base in ("momentum_12_1", "default_book"):
    d = (m - pd.Series(books["cost_0.004"][base]["daily"]).reindex(m.index)).dropna()
    bl = blocks(d)
    paired[base] = {"mean_per_20d": float(bl.mean()), "t": tstat(bl), "blocks": int(len(bl))}
imp = pd.Series(models[-1].booster_.feature_importance("gain"), index=mr.X_COLS).sort_values(ascending=False)
res = {"source": src, "tag": tag, "plan": "reports/monthly_rank_plan.md", "members_file": bool(members_file),
       "window": [str(lo.date()), str(hi.date())], "folds": len(info),
       "fold_info": [{"k": f.k, "test_start": str(f.test_start.date()), "test_end": str(f.test_end.date()),
                      "n_train": f.n_train, "train_last_label_end": str(f.train_last_label_end.date()),
                      "embargo_cut": str(f.embargo_cut.date())} for f in info],
       "names_per_day": {"model_rows": float(oos_w.groupby("date").size().median()),
                         "default_rows": float(dft_w.groupby("date").size().median())},
       "rank_ic": ic, "books": books, "paired_vs_baselines": paired,
       "importance_last_fold": {k: round(float(v / imp.sum()), 4) for k, v in imp.head(12).items()},
       "params": mr.PARAMS, "horizon": mr.HORIZON, "sample_every": mr.SAMPLE_EVERY,
       "seconds": round(time.time() - t0)}
json.dump(res, open(out, "w"), indent=1, default=str)
print(f"[{tag}] IC {json.dumps(ic)}\n[{tag}] paired {json.dumps(paired)}\n[{tag}] done ({time.time() - t0:.0f}s)")
