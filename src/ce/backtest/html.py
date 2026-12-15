"""Static HTML report (one file per run). Charts use plotly.js from its CDN."""
from __future__ import annotations

import html
import json
from pathlib import Path

import plotly.graph_objects as go


def _fmt(v, pct=False):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.1%}" if pct else f"{v:.3f}"
    return html.escape(str(v))


def _levels_table(rep):
    rows = []
    for lv, st in rep["levels"].items():
        if not st.get("n"):
            rows.append(f"<tr><td>{lv}</td><td>0</td><td colspan=4>no signals</td></tr>")
            continue
        lo, hi = st["hit_ci"]
        rows.append(f"<tr><td>{lv}</td><td>{st['n']}</td><td>{st['hit_rate']:.1%} ({lo:.0%}–{hi:.0%})</td>"
                    f"<td>{st['avg_R']:+.3f}</td><td>{st['avg_ret_net']:+.2%}</td><td>{st['avg_hold_days']:.1f}</td></tr>")
    return ("<table><tr><th>Level</th><th>Signals</th><th>Hit rate (95% CI)</th><th>Avg R</th>"
            "<th>Avg return after costs</th><th>Avg days held</th></tr>" + "".join(rows) + "</table>")


def _figs(rep):
    out = []
    for name, p in rep.get("portfolio", {}).items():
        if not p.get("curve"):
            continue
        d, e, b = zip(*p["curve"])
        f = go.Figure()
        f.add_scatter(x=d, y=e, name=f"Engine ({name})")
        f.add_scatter(x=d, y=b, name="Index buy-and-hold", line=dict(dash="dot"))
        f.update_layout(title=f"Equity vs index: {name}", height=340, margin=dict(l=40, r=10, t=40, b=30))
        out.append(f)
    tab = rep["calibration_all"]["table"]
    if tab:
        f = go.Figure()
        f.add_scatter(x=[r["mean_pred"] for r in tab], y=[r["hit_rate"] for r in tab], mode="markers+lines", name="observed",
                      text=[f"n={r['n']}" for r in tab])
        f.add_scatter(x=[0, 1], y=[0, 1], name="perfect", line=dict(dash="dot"))
        f.update_layout(title=f"Calibration (ECE {rep['calibration_all']['ece_pp']:.1f} pp)", height=340,
                        xaxis_title="predicted", yaxis_title="observed", margin=dict(l=40, r=10, t=40, b=30))
        out.append(f)
    folds = rep.get("folds", [])
    if folds:
        f = go.Figure()
        for c in sorted({k for fo in folds for k in fo.get("weights", {})}):
            f.add_bar(x=[fo["test_start"] for fo in folds], y=[fo.get("weights", {}).get(c, 0) for fo in folds], name=c)
        f.update_layout(title="Stacker weight per check, per fold", barmode="group", height=340,
                        margin=dict(l=40, r=10, t=40, b=30))
        out.append(f)
    return out


def write_html(reps: list[dict], path: Path) -> Path:
    parts = []
    for i, rep in enumerate(reps):
        figs = "".join(f.to_html(full_html=False, include_plotlyjs=("cdn" if (i == 0 and j == 0) else False))
                       for j, f in enumerate(_figs(rep)))
        gate = "".join(f"<li>{html.escape(k)}: <b>{'pass' if v else 'fail'}</b></li>"
                       for k, v in rep["gate"].get("v1.1", {}).items())
        eff = rep.get("efficiency", {})
        parts.append(f"""<section><h2>{html.escape(rep['title'])}</h2>
<p class=src>Data: {html.escape(rep['source'])} · test period {rep['period'][0]} to {rep['period'][1]} ·
holdout locked from {rep['holdout_start']}</p>
{_levels_table(rep)}
<p>Base rate {rep['all_predictions']['base_rate']:.1%} · AUC primary {_fmt(rep['all_predictions'].get('auc_primary'))} ·
conformal 80% range coverage {_fmt(rep.get('conformal', {}).get('coverage'), True)} ·
expensive checks run on {_fmt(eff.get('candidate_share'), True)} of stock-days ·
paths saved {_fmt(eff.get('path_saving'), True)}</p>
<h3>Acceptance gate (v1.1)</h3><ul>{gate}</ul>{figs}</section>""")
    doc = f"""<!doctype html><html><head><meta charset=utf-8><title>Confidence Engine report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:auto;padding:16px;color:#222}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.warn{{background:#fff4d6;padding:8px;border-radius:6px}}.src{{color:#666}}</style>
</head><body><h1>Confidence Engine: walk-forward report</h1>
<p class=warn>{html.escape(reps[0]['disclaimer'])} Hit rates and returns are from a walk-forward backtest with costs,
not a promise of future results.</p>{''.join(parts)}
<script type=application/json id=data>{html.escape(json.dumps(reps, default=str))}</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc)
    return path
