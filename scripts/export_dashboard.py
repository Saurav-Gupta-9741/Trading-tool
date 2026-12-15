"""Flatten the backtest reports into small CSV files for the published report page."""
import csv
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "reports"
OUT = R / "dashboard"
OUT.mkdir(exist_ok=True)
NAMES = {"null": "No edge", "weak": "Weak edge", "strong": "Strong edge"}


def w(name, rows):
    with open(OUT / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


lv, eq, cal, folds, cost, gate, eff, port = [], [], [], [], [], [], [], []
for key, label in NAMES.items():
    p = R / f"backtest_synthetic_{key}.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text())
    for level, st in r["levels"].items():
        if st.get("n"):
            lv.append({"market": label, "level": level, "signals": st["n"], "hit_rate": round(st["hit_rate"], 4),
                       "hit_low": round(st["hit_ci"][0], 4), "hit_high": round(st["hit_ci"][1], 4),
                       "avg_R": round(st["avg_R"], 4), "avg_R_low": round(st["avg_R_ci"][0], 4),
                       "avg_R_high": round(st["avg_R_ci"][1], 4), "avg_return_after_costs": round(st["avg_ret_net"], 5)})
            if level in ("HIGH", "HIGH+LOW"):
                for c, v in st["avg_ret_by_cost"].items():
                    cost.append({"market": label, "level": level, "cost": c, "avg_return": round(v, 5)})
        else:
            lv.append({"market": label, "level": level, "signals": 0, "hit_rate": None, "hit_low": None, "hit_high": None,
                       "avg_R": None, "avg_R_low": None, "avg_R_high": None, "avg_return_after_costs": None})
    for name, pf in r["portfolio"].items():
        port.append({"market": label, "portfolio": name, "total_return": round(pf["total_return"], 4),
                     "cagr": round(pf["cagr"], 4), "max_drawdown": round(pf["max_dd"], 4), "trades": pf["trades"],
                     "index_total_return": round(pf["bench_total_return"], 4), "index_max_drawdown": round(pf["bench_max_dd"], 4)})
        for d, e, b in pf["curve"]:
            eq.append({"market": label, "portfolio": name, "date": d, "engine": round(e / 1e6, 4), "index": round(b / 1e6, 4)})
    for row in r["calibration_all"]["table"]:
        cal.append({"market": label, "predicted": round(row["mean_pred"], 4), "observed": round(row["hit_rate"], 4), "n": int(row["n"])})
    for fo in r["folds"]:
        for c, v in fo.get("weights", {}).items():
            folds.append({"market": label, "test_start": fo["test_start"], "check": c, "weight": round(v, 4),
                          "dropped": c in fo.get("dropped", [])})
    for k, v in r["gate"]["v1.1"].items():
        gate.append({"market": label, "rule": k, "pass": "pass" if v else "fail"})
    e = r["efficiency"]
    eff.append({"market": label, "stock_days": e["stock_days"], "candidate_share": round(e["candidate_share"], 4),
                "path_saving": round(e["path_saving"], 4), "llm_calls_full": e["llm_calls_if_all"],
                "llm_calls_cascade": e["llm_calls_cascade_adaptive_est"], "runtime_s": e["runtime_s"],
                "ece_pp": round(r["calibration_all"]["ece_pp"], 2),
                "conformal_coverage": round(r.get("conformal", {}).get("coverage", float("nan")), 4),
                "auc_primary": round(r["all_predictions"]["auc_primary"], 4), "base_rate": round(r["all_predictions"]["base_rate"], 4),
                "test_from": r["period"][0], "test_to": r["period"][1], "holdout_from": r["holdout_start"]})
for n, rows in [("levels.csv", lv), ("equity.csv", eq), ("calibration.csv", cal), ("weights.csv", folds),
                ("costs.csv", cost), ("gate.csv", gate), ("summary.csv", eff), ("portfolio.csv", port)]:
    if rows:
        w(n, rows)
print(sorted(p.name for p in OUT.iterdir()))

# learning loop replay (separate ledger in data/demo)
led = R.parent / "data" / "demo" / "ledger.jsonl"
if led.exists():
    rows = []
    for line in led.read_text().splitlines():
        e = json.loads(line)
        p = e["payload"]
        if e["kind"] == "model_change":
            rows.append({"date": p.get("when") or p.get("as_of"), "event": p.get("event"), "check": p.get("check") or "",
                         "live_hit_rate": round(p["live_rate"], 4) if "live_rate" in p else None,
                         "backtest_hit_rate": round(p["backtest_rate"], 4) if "backtest_rate" in p else None,
                         "outcomes": p.get("n")})
    if rows:
        w("learning.csv", rows)
    m = json.loads((R / "demo" / "learning_metrics.json").read_text())
    w("replay_levels.csv", [{"level": k, "signals": v["n"], "hit_rate": round(v["hit_rate"], 4) if v["hit_rate"] is not None else None,
                             "avg_R": round(v["avg_R"], 4) if v.get("avg_R") is not None else None} for k, v in m["levels"].items()])
print(sorted(p.name for p in OUT.iterdir()))
