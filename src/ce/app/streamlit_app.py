"""Dashboard: `ce app`. Shows tonight's cards, backtest reports, and the ledger's health. Read-only."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ce.config import DISCLAIMER, SETTINGS
from ce.ledger.ledger import Ledger

st.set_page_config(page_title="Confidence Engine", layout="wide")
st.title("Confidence Engine")
st.warning(DISCLAIMER + " Odds are estimates from past data, never guarantees.")

tab_cards, tab_bt, tab_ledger = st.tabs(["Tonight's signals", "Backtests", "Ledger and learning"])

with tab_cards:
    cards_dir = SETTINGS.reports_dir / "cards"
    # cards/<market>/cards_*.json per market (nse_mirror, world_us), cards/cards_*.json for the original layout
    files = sorted(cards_dir.glob("**/cards_*.json"), key=lambda p: (p.stem, p.parent.name)) if cards_dir.exists() else []
    if not files:
        st.info("No cards yet. Run `ce nightly` after `ce download`.")
    else:
        f = st.selectbox("Night", files[::-1], format_func=lambda p: p.stem.replace("cards_", "") +
                         ("" if p.parent == cards_dir else f" ({p.parent.name})"))
        cards = json.loads(Path(f).read_text())
        for c in cards:
            with st.expander(f"{c['symbol']}: {c['level']} · odds {c['odds']:.0%} ({c['checks_agree']}/{c['checks_active']} checks agree)", expanded=c["level"] == "HIGH"):
                a, b, d = st.columns(3)
                a.metric("Entry zone", f"{c['entry_zone'][0]:.1f} – {c['entry_zone'][1]:.1f}")
                b.metric("Stop", f"{c['stop']:.1f}")
                d.metric("Target", f"{c['target']:.1f}")
                st.write("**Why:** " + (" ".join(c["why"]) if isinstance(c.get("why"), list) else str(c.get("why", ""))))
                if c.get("results_due_soon"):
                    st.warning(f"Results are due within {SETTINGS.results_blackout_days} trading days, so this "
                               f"{c.get('level_before_filters', 'signal')} signal is shown as NO TRADE.")
                if c.get("vix_pause"):
                    st.warning("Market volatility is high: the paper portfolio takes no new entries today.")
                st.json({k: c[k] for k in ("votes", "range_20d_80pct", "holding_days", "track_record_high", "model_trained_until") if k in c})

with tab_bt:
    reps = sorted(SETTINGS.reports_dir.glob("backtest_*.json"))
    if not reps:
        st.info("No backtest yet. Run `ce demo` or `ce backtest --source real`.")
    else:
        f = st.selectbox("Report", reps, format_func=lambda p: p.stem)
        rep = json.loads(Path(f).read_text())
        st.caption(f"{rep['source']} · test {rep['period'][0]} to {rep['period'][1]} · holdout locked from {rep['holdout_start']}")
        st.dataframe(pd.DataFrame(rep["levels"]).T[["n", "hit_rate", "avg_R", "avg_ret_net", "avg_hold_days"]])
        for name, p in rep.get("portfolio", {}).items():
            if p.get("curve"):
                d, e, b = zip(*p["curve"])
                fig = go.Figure([go.Scatter(x=d, y=e, name="Engine"), go.Scatter(x=d, y=b, name="Index", line=dict(dash="dot"))])
                fig.update_layout(title=f"Equity vs index ({name})", height=320)
                st.plotly_chart(fig, use_container_width=True)
        st.subheader("Acceptance gate")
        st.json(rep["gate"])

with tab_ledger:
    lg = Ledger(SETTINGS.ledger_path)
    if not SETTINGS.ledger_path.exists():
        st.info("Ledger is empty.")
    else:
        v = lg.verify()
        (st.success if v.ok else st.error)(f"Ledger chain: {v}")
        ev = pd.DataFrame([{"seq": e["seq"], "ts": e["ts"], "kind": e["kind"]} for e in lg.events()])
        st.dataframe(ev["kind"].value_counts())
        st.dataframe(ev.tail(50))
