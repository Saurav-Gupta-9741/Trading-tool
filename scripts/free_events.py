"""Test of free results-date features on the monthly rank model's saved US out-of-sample rows
(reports/free_events_plan.md). No retraining. Research only, paper only. Run through the shared queue.

    python scripts/free_events.py SOURCE OOS_PARQUET OUT_JSON EARLIER_COMPARE_DIR
"""
import glob
import json
import sys
import time

import numpy as np
import pandas as pd

from ce.backtest.overfit import expected_max_sharpe, probabilistic_sharpe
from ce.config import SETTINGS as S
from ce.data import store
from ce.features.earnings_events import blend, ear_panel, eap_flag
from ce.models import monthly_rank as mr

src, oos_path, out, cdir = sys.argv[1:5]
N_TRIALS, COST = 55, 0.004
t0 = time.time()
data = store.load(src)
prices, index, cal = data["prices"], data["index"], data["results_calendar"]
idx_close = index.set_index(pd.to_datetime(index["date"]))["close"]
rows = pd.read_parquet(oos_path)
rows["date"] = pd.to_datetime(rows["date"])
ear = ear_panel(prices, idx_close, cal, hold=63)
rows = rows.merge(ear, on=["date", "symbol"], how="left")
rows["eap"] = eap_flag(rows, cal, ahead=30, min_age=300)
rows = blend(rows, "score", "ear", out="score_ear")
rows = blend(rows, "score", "eap", out="score_eap")
cover = {"ear": float(rows["ear"].notna().mean()), "eap": float(rows["eap"].notna().mean()),
         "eap_flag_share": float(rows["eap"].mean())}
print(f"rows {rows.shape} {rows['date'].min().date()}..{rows['date'].max().date()} cover {cover} "
      f"({time.time() - t0:.0f}s)", flush=True)

ic = {k: mr.rank_ic(rows, k) for k in ("score", "ear", "eap", "score_ear", "score_eap")}


def blocks(x: pd.Series, k=20):
    lr = np.log1p(x.dropna().to_numpy())
    n = len(lr) // k
    return np.expm1(lr[: n * k].reshape(n, k).sum(1))


def tstat(b):
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std(ddof=1) > 0 else None


books, daily = {}, {}
for name, col in (("model", "score"), ("model_ear", "score_ear"), ("model_eap", "score_eap")):
    eq, _, st = mr.book(rows, prices, S, score=col, cost=COST, index=index)
    r = eq.pct_change().dropna()
    b = st["universe_curve"].reindex(eq.index).ffill().pct_change()
    daily[name] = (r - b.reindex(r.index)).dropna()
    hb = blocks(daily[name])
    books[name] = {"cagr": st["cagr"], "max_dd": st["max_dd"], "turnover": st["avg_turnover"],
                   "basket_cagr": st["universe_eq"]["cagr"], "vs_basket": st["hedged_universe"],
                   "vs_basket_block_t": tstat(hb), "excess_vs_index": st["excess_cagr_vs_index"],
                   "start": st["start"], "end": st["end"]}
    print(f"{name:10s} cagr {st['cagr']:.3f} dd {st['max_dd']:.3f} basket {st['universe_eq']['cagr']:.3f} "
          f"vsB {st['hedged_universe']['cagr']:.4f} t {st['hedged_universe']['t']:.2f} turn {st['avg_turnover']:.2f}",
          flush=True)

earlier = []
for f in sorted(glob.glob(f"{cdir}/*.json")):
    try:
        h = (json.load(open(f)).get("ranked_portfolio") or {}).get("hedged_universe") or {}
    except Exception:
        continue
    if h.get("sharpe") is not None:
        earlier.append(h["sharpe"] / np.sqrt((240 if ("_in" in f or "nse" in f) else 252) / 20))
this = [blocks(daily[k]).mean() / blocks(daily[k]).std(ddof=1) for k in daily]
srs = np.asarray([x for x in earlier + this if np.isfinite(x)])
bar = expected_max_sharpe(N_TRIALS, float(srs.var(ddof=1)))
paired, dsr = {}, {}
for k in ("model_ear", "model_eap"):
    d = (daily[k] - daily["model"].reindex(daily[k].index)).dropna()
    pb = blocks(d)
    paired[k] = {"mean_per_20d": float(pb.mean()), "t": tstat(pb), "blocks": int(len(pb))}
    hb = blocks(daily[k])
    dsr[k] = {"deflated_sharpe": probabilistic_sharpe(hb, bar), "sharpe_per_20d": float(hb.mean() / hb.std(ddof=1)),
              "luck_bar_per_20d": bar, "n_trials": N_TRIALS, "trial_sharpes_seen": int(len(srs))}
verdict = {k: bool((books[k]["vs_basket"]["t"] or 0) > 2 and books[k]["vs_basket"]["cagr"] > books["model"]["vs_basket"]["cagr"])
           for k in ("model_ear", "model_eap")}
res = {"plan": "reports/free_events_plan.md", "source": src, "rows": oos_path, "cost": COST, "coverage": cover,
       "rank_ic": ic, "books": books, "paired_vs_model": paired, "deflated_sharpe": dsr, "passes": verdict,
       "seconds": round(time.time() - t0)}
json.dump(res, open(out, "w"), indent=1, default=str)
print(json.dumps({"rank_ic": ic, "paired": paired, "dsr": dsr, "passes": verdict}, indent=1, default=str))
