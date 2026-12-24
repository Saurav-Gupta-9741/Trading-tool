"""Honest backtest report: numbers, confidence intervals, gate check, and a self-contained HTML page."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ce.backtest.portfolio import cagr, max_drawdown, simulate
from ce.backtest.ranked import simulate_ranked
from ce.backtest.stress import block_boot_means, day_index
from ce.config import DISCLAIMER
from ce.confidence.conformal import reliability
from ce.confidence.scoring import wilson_lower


def _auc(p, y):
    from sklearn.metrics import roc_auc_score

    ok = np.isfinite(p) & np.isfinite(y)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 50 and len(np.unique(y[ok])) == 2 else float("nan")


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0, dates=None, block: int | None = None) -> tuple[float, float]:
    """95% interval for the mean of ``x`` by a moving-block bootstrap over blocks of ``block`` consecutive trading days
    (default: the label horizon), so overlapping outcome windows are not counted as independent trades.

    ``dates`` gives each row's decision date; without it the rows are taken as consecutive days in the order given.
    """
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 5:
        return float("nan"), float("nan")
    day = day_index(None if dates is None else np.asarray(dates)[ok], int(ok.sum()))
    m = block_boot_means(x[ok], day, block, n, seed)
    return float(np.nanquantile(m, 0.025)), float(np.nanquantile(m, 0.975))


def trade_stats(rows: pd.DataFrame, cost_base: float, costs=(0.003, 0.004, 0.005), block: int | None = None) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    y, r = rows["label"].to_numpy(float), rows["r_mult"].to_numpy(float)
    ret = rows["ret_net"].to_numpy(float)
    gross = ret + cost_base
    dates = rows["date"].to_numpy() if "date" in rows else None
    lo, hi = boot_ci(y, dates=dates, block=block)
    if not np.isfinite(lo):                     # too few rows to bootstrap: Wilson on rows (still too narrow if they overlap)
        k = y.sum()
        lo, hi = wilson_lower(k, n, 1.96), 1 - wilson_lower(n - k, n, 1.96)
    rlo, rhi = boot_ci(r, dates=dates, block=block)
    return {"n": n, "hit_rate": float(y.mean()), "hit_ci": [lo, hi], "avg_R": float(np.nanmean(r)), "avg_R_ci": [rlo, rhi],
            "avg_ret_net": float(np.nanmean(ret)), "avg_hold_days": float(rows["hold_days"].mean()),
            "avg_ret_by_cost": {f"{c:.1%}": float(np.nanmean(gross - c)) for c in costs}}


def build_report(res, data: dict, s, title: str, source_note: str) -> dict:
    o = res.oos.copy()
    closes = data["prices"].pivot_table(index="date", columns="symbol", values="close").sort_index().ffill()
    idx = data["index"].set_index("date")["close"].sort_index()
    rep: dict = {"title": title, "source": source_note, "disclaimer": DISCLAIMER, "settings": res.settings,
                 "holdout_start": str(res.holdout_start.date()), "efficiency": res.efficiency,
                 "period": [str(o["date"].min().date()), str(o["date"].max().date())], "folds": res.folds,
                 "decay_history": res.decay_history}
    y = o["label"].to_numpy(float)
    rep["all_predictions"] = {"n": len(o), "base_rate": float(y.mean()), "auc_primary": _auc(o["p_primary"].to_numpy(), y),
                              "avg_R_all": float(o["r_mult"].mean())}
    cand = o[o["candidate"]]
    rep["candidates"] = {"n": len(cand), "auc_stacked": _auc(cand["prob"].to_numpy(), cand["label"].to_numpy(float)),
                         "auc_primary": _auc(cand["p_primary"].to_numpy(), cand["label"].to_numpy(float))}
    rep["levels"] = {lv: trade_stats(o[o["level"] == lv], s.cost_round_trip, block=s.horizon) for lv in ("HIGH", "LOW", "NO TRADE")}
    rep["levels"]["HIGH+LOW"] = trade_stats(o[o["level"].isin(["HIGH", "LOW"])], s.cost_round_trip,
                                              block=s.horizon)
    tab, ece = reliability(cand["prob"].to_numpy(), cand["label"].to_numpy(float))
    rep["calibration"] = {"ece_pp": ece, "table": tab.round(4).to_dict("records")}
    tab_all, ece_all = reliability(o["prob"].to_numpy(), y)
    rep["calibration_all"] = {"ece_pp": ece_all, "table": tab_all.round(4).to_dict("records")}
    if "fwd_lo" in o:
        cov = ((o["fwd_ret"] >= o["fwd_lo"]) & (o["fwd_ret"] <= o["fwd_hi"])).mean()
        rep["conformal"] = {"target": 0.8, "coverage": float(cov), "avg_width": float((o["fwd_hi"] - o["fwd_lo"]).mean())}
    # check-level hit rates when each check voted "support"
    rep["checks"] = {}
    for c in ("paths", "lookalike", "llm_judge", "smart_money", "cross_market"):
        m = (o["candidate"]) & (o.get(f"v_{c}", 0) == 1)
        rep["checks"][c] = {"n_support": int(m.sum()), "hit_rate_support": float(o.loc[m, "label"].mean()) if m.any() else None,
                            "avg_R_support": float(o.loc[m, "r_mult"].mean()) if m.any() else None}
    # paper portfolio
    port = {}
    for name, lv in (("HIGH", ("HIGH",)), ("HIGH+LOW", ("HIGH", "LOW"))):
        eq, trades = simulate(o, closes, s, levels=lv, results_calendar=data.get("results_calendar"),
                              prices=data.get("prices"))
        if eq.empty:
            port[name] = None
            continue
        b = idx.reindex(eq.index).ffill()
        b = b / b.iloc[0] * s.capital
        port[name] = {"total_return": float(eq["equity"].iloc[-1] / s.capital - 1), "cagr": cagr(eq["equity"]),
                      "max_dd": max_drawdown(eq["equity"]), "trades": len(trades),
                      "hit_rate": float(trades["label"].mean()) if len(trades) else None,
                      "bench_total_return": float(b.iloc[-1] / b.iloc[0] - 1), "bench_cagr": cagr(b), "bench_max_dd": max_drawdown(b),
                      "avg_exposure_positions": float(eq["open_positions"].mean()),
                      "curve": [[str(d.date()), round(float(v), 2), round(float(bv), 2)]
                                for d, v, bv in zip(eq.index[::5], eq["equity"].iloc[::5], b.iloc[::5])]}
    rep["portfolio"] = port
    # ranked portfolio: top-n by the predicted forward return, stats only (no daily curve in the JSON)
    rep["ranked_portfolio"] = (simulate_ranked(o, data["prices"], s, score="rank_score" if "rank_score" in o else "fwd_mid", index=idx)[2]
                               if "fwd_mid" in o and o["fwd_mid"].notna().any() else None)
    rep["gate"] = gate(rep)
    if res.importance is not None:
        rep["feature_importance"] = (res.importance / res.importance.sum()).round(4).head(12).to_dict()
    return rep


def gate(rep: dict) -> dict:
    h = rep["levels"].get("HIGH", {"n": 0})
    p = (rep.get("portfolio") or {}).get("HIGH") or {}
    hl = rep["levels"].get("HIGH+LOW", {"n": 0})
    q = (rep.get("portfolio") or {}).get("HIGH+LOW") or {}
    # a book that never traded neither beats the index nor falls less than it (0% vs a falling index is not a pass)
    traded = bool(p) and p.get("trades", 0) > 0
    v10 = {"hit_rate_high>=55%": h.get("n", 0) > 0 and h["hit_rate"] >= 0.55,
           "beats_nifty_after_costs": traded and p["total_return"] > p["bench_total_return"],
           "drawdown_below_nifty": traded and abs(p["max_dd"]) < abs(p["bench_max_dd"]),
           "calibration_error<5pp": rep["calibration"]["ece_pp"] < 5,
           "n_high>=30": h.get("n", 0) >= 30}
    v11 = {"n_signals>=100": hl.get("n", 0) >= 100,
           "expectancy_lower_bound>0": hl.get("n", 0) > 0 and hl["avg_R_ci"][0] > 0,
           "calibration_error<5pp": rep["calibration"]["ece_pp"] < 5,
           # judged on the portfolio that actually trades (HIGH+LOW); it must also make money, not just lose less
           "beats_nifty_risk_adjusted": bool(q) and q["cagr"] > 0 and
           (q["cagr"] / max(abs(q["max_dd"]), 1e-9)) > (q["bench_cagr"] / max(abs(q["bench_max_dd"]), 1e-9))}
    return {"v1.0": v10, "v1.0_pass": all(v10.values()), "v1.1": v11, "v1.1_pass": all(v11.values())}


def save(rep: dict, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{stem}.json"
    p.write_text(json.dumps(rep, indent=1, default=str))
    return p
