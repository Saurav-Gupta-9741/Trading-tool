import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from ce.config import SETTINGS
from ce.data import store
from ce.backtest.ranked import simulate_ranked
OUT = "/mnt/project-files/confidence-engine-charts"
data = store.load("nse_mirror")
o = pd.read_parquet("/home/user/confidence-engine/data/r3_in_base_oos.parquet")
p = data["prices"]; p = p.assign(date=pd.to_datetime(p["date"]))

# ---- 1. one stock, candles + HIGH trades (non-overlapping, as one position at a time would trade)
SYM, A, B = "RELIANCE", "2021-03-10", "2021-07-10"
c = p[(p.symbol == SYM) & (p.date >= A) & (p.date <= B)].sort_values("date").reset_index(drop=True)
h = o[(o.symbol == SYM) & (o.level == "HIGH") & (o.date >= A) & (o.date <= B)].sort_values("date")
trades, busy = [], pd.Timestamp.min
for _, r in h.iterrows():
    if r.entry_date <= busy or pd.isna(r.exit_date):
        continue
    trades.append(r); busy = r.exit_date
x = {d: i for i, d in enumerate(c.date)}
fig, ax = plt.subplots(figsize=(13, 6.5), dpi=130)
up = c.close >= c.open
for i, r in c.iterrows():
    col = "#2e7d32" if up[i] else "#c62828"
    ax.vlines(i, r.low, r.high, color=col, lw=0.8)
    ax.add_patch(plt.Rectangle((i - 0.35, min(r.open, r.close)), 0.7, max(abs(r.close - r.open), 0.01), color=col))
wins = 0
for t in trades:
    i0, i1 = x.get(t.entry_date), x.get(t.exit_date)
    if i0 is None or i1 is None:
        continue
    stop, tgt = t.entry - SETTINGS.stop_atr * t.atr, t.entry + SETTINGS.target_atr * t.atr
    ax.hlines(t.entry, i0, i1, color="#1565c0", lw=1.6)
    ax.hlines(tgt, i0, i1, color="#2e7d32", lw=1.2, ls="--")
    ax.hlines(stop, i0, i1, color="#c62828", lw=1.2, ls="--")
    ax.plot(i0, t.entry, marker="^", color="#1565c0", ms=10)
    won = t.label == 1; wins += won
    ax.plot(i1, t.exit, marker="o", color="#2e7d32" if won else "#c62828", ms=8)
    ax.annotate(f"{t.r_mult:+.1f}R", (i0, stop),
                textcoords="offset points", xytext=(-6, -14), fontsize=9, ha="left", color="#2e7d32" if won else "#c62828")
ticks = list(range(0, len(c), 10))
ax.set_xticks(ticks); ax.set_xticklabels([c.date[i].strftime("%d %b") for i in ticks])
ax.set_title(f"{SYM}: tool's HIGH signals, Mar to Jul 2021 (out-of-sample backtest, prices split-adjusted)\n"
             f"{len(trades)} trades, {wins} hit target. Blue = entry at next open, green dashed = target (+2 ATR), "
             f"red dashed = stop (-1 ATR), dot = exit; label = result in R (1R = the planned loss). Shown odds: 38% each", fontsize=10)
ax.set_ylabel("Price (Rs)"); ax.grid(alpha=0.25)
fig.text(0.01, 0.01, "Research only, not investment advice. Past backtest results do not predict future returns.", fontsize=8, color="#666")
fig.tight_layout(); fig.savefig(f"{OUT}/1_reliance_signals.png"); plt.close(fig)

# ---- 2. portfolios vs Nifty
idx = data["index"].assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["close"]
res = {}
for name, score in [("Tool: top-10 ranked", "fwd_mid"), ("Simple momentum rule (12-1 month, top-10)", "mom_12_1")]:
    eq, tr, st = simulate_ranked(o, p, SETTINGS, score=score, index=data["index"])
    res[name] = (eq, st)
eq0 = res["Tool: top-10 ranked"][0]
fig, ax = plt.subplots(figsize=(12, 6), dpi=130)
for name, (eq, st) in res.items():
    ax.plot(eq.index, eq / eq.iloc[0], label=f"{name}: {st['cagr']:.1%} a year, worst fall {st['max_dd']:.0%}", lw=1.6)
n = idx.reindex(eq0.index).ffill(); n = n / n.iloc[0]
dd = (n / n.cummax() - 1).min(); yrs = (n.index[-1] - n.index[0]).days / 365.25
ax.plot(n.index, n, label=f"Nifty 50 (NIFTYBEES) buy and hold: {n.iloc[-1] ** (1 / yrs) - 1:.1%} a year, worst fall {dd:.0%}", lw=1.6, color="#444")
ax.set_yscale("log"); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"Rs {v:g}")); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_yticks([0.75, 1, 1.5, 2, 3, 4]); ax.grid(alpha=0.25); ax.legend(loc="upper left", fontsize=9)
ax.set_title("Rs 1 invested, 2015 to 2025, out-of-sample, after 0.4% cost per round trip", fontsize=11)
fig.text(0.01, 0.01, "Research only, not investment advice. India data: NSE bhavcopy via a public mirror.", fontsize=8, color="#666")
fig.tight_layout(); fig.savefig(f"{OUT}/2_portfolio_vs_nifty.png"); plt.close(fig)
summary = {k: {"cagr": v[1]["cagr"], "max_dd": v[1]["max_dd"], "hedged_index": v[1].get("hedged_index"),
               "basket": v[1]["universe_eq"]} for k, v in res.items()}
summary["nifty"] = {"cagr": float(n.iloc[-1] ** (1 / yrs) - 1), "max_dd": float(dd)}
print(json.dumps(summary, default=float, indent=1))
