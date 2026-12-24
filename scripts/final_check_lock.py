"""ONE-TIME test on the locked last 12 months (plan: reports/final_check_plan.md, committed before any run).

    python scripts/final_check_lock.py engine|monthly SOURCE LOCK_START DATA_END OUT_JSON

Refuses to run if the market's ledger already holds a final_check event for the same kind. Research only, paper only."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ce.config import SETTINGS as S
from ce.data import store
from ce.ledger.ledger import Ledger

kind, src, lock, end, out = sys.argv[1:6]
lock, end = pd.Timestamp(lock), pd.Timestamp(end)
LEDGER_DIR = Path("/mnt/project-files/confidence-engine-live/ledger")
lg = Ledger(LEDGER_DIR / f"ledger_{src}.jsonl")
if any(e.get("payload", e).get("kind") == kind for e in lg.events("final_check")):
    sys.exit(f"final_check ({kind}) already recorded for {src}; the holdout is spent")

data = store.load(src)
for k, v in list(data.items()):
    if isinstance(v, pd.DataFrame) and "date" in v.columns:
        data[k] = v[pd.to_datetime(v["date"]) <= end].copy()
s0 = replace(S, holdout_months=0)
members = None
if src == "world_us":
    pit = "/home/user/wt/us-survivor/data/pit_src/louissll/"
    s0 = replace(s0, universe_members_file=pit + "sp500_historical_components.csv",
                 universe_members_changes=pit + "sp500_changes.csv")
    from ce.data.members import load_members
    members = load_members(s0.universe_members_file, s0.universe_members_changes)

if kind == "engine":
    from ce.backtest import engine, report
    res = engine.run(data, s0, test_from=lock)
    rep = report.build_report(res, data, s0, f"FINAL CHECK on the locked holdout ({src})", src)
    rep["lock_start"], rep["data_end"] = str(lock.date()), str(end.date())
    Path(out).write_text(json.dumps(rep, indent=1, default=str))
    summary = {"levels": rep["levels"], "gate": rep["gate"], "portfolio": rep.get("portfolio"),
               "ranked_portfolio": rep.get("ranked_portfolio")}
else:
    from ce.models import monthly_rank as mr
    prices, index = data["prices"], data.get("index")
    panel = mr.build_panel(data, s0, members=members)
    oos, info = mr.walk_forward_scores(panel, prices["date"].unique(), s0)
    oos = oos[oos["date"] >= lock].copy()

    def blocks(x, k=20):
        lr = np.log1p(x.dropna().to_numpy()); n = len(lr) // k
        return np.expm1(lr[: n * k].reshape(n, k).sum(1))

    summary = {"window": [str(oos["date"].min().date()), str(oos["date"].max().date())] if len(oos) else None,
               "rows": int(len(oos)), "rank_ic": {c: mr.rank_ic(oos, c) for c in ("score", "mom_12_1")}, "books": {}}
    for cost in (0.004, 0.003):
        bk = {}
        for sc in ("score", "mom_12_1"):
            eq, _, st = mr.book(oos, prices, s0, score=sc, cost=cost, index=index)
            bk[sc] = {"cagr": st["cagr"], "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1), "max_dd": st["max_dd"],
                      "basket_cagr": st["universe_eq"]["cagr"],
                      "basket_total": float(st["universe_curve"].iloc[-1] / st["universe_curve"].iloc[0] - 1),
                      "vs_basket": st["hedged_universe"], "index": st.get("index"),
                      "excess_vs_index": st.get("excess_cagr_vs_index"), "turnover": st["avg_turnover"],
                      "_daily": eq.pct_change().dropna()}
        d = (bk["score"]["_daily"] - bk["mom_12_1"]["_daily"].reindex(bk["score"]["_daily"].index)).dropna()
        b = blocks(d)
        bk["paired_t_vs_momentum"] = float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 else None
        for sc in ("score", "mom_12_1"):
            bk[sc].pop("_daily")
        summary["books"][f"cost_{cost}"] = bk
    Path(out).write_text(json.dumps(summary, indent=1, default=str))

lg.append("final_check", {"kind": kind, "source": src, "lock_start": str(lock.date()), "data_end": str(end.date()),
                          "plan": "reports/final_check_plan.md", "result_file": out,
                          "summary": json.loads(json.dumps(summary, default=str))})
print(json.dumps(summary, indent=1, default=str)[:6000])
