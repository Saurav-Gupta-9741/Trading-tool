"""Final audit of the saved out-of-sample rows (no retraining, holdout untouched). Research only, paper only.

    python scripts/final_audit.py OUT_JSON MR_IN MR_US MR_BR DEFAULT_IN DEFAULT_US

For the monthly rank model's top 10 and the default ranked book in each market: costs at 0.2%, 0.4% and 0.8% round
trip; calendar-year returns against the equal-weight basket; the book with its three biggest profit makers removed;
the deflated Sharpe with every ranked-book version tried so far; and leak checks (feature timing, outcome timing,
purge, next-open availability, overnight-gap IC, and the bias of an index built as an average of log returns)."""
import glob
import json
import sys
import time

import numpy as np
import pandas as pd

from ce.backtest.overfit import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe
from ce.backtest.ranked import hedged, simulate_ranked
from ce.config import SETTINGS as S
from ce.data import store
from ce.models import monthly_rank as mr

out, mr_in, mr_us, mr_br, dft_in, dft_us = sys.argv[1:7]
t0 = time.time()
MARKETS = {"in": ("nse_mirror", mr_in, dft_in, "reports/compare/mr_in.json"),
           "us": ("world_us", mr_us, dft_us, "reports/compare/mr_us_pit.json"),
           "br": ("world_br", mr_br, None, "reports/compare/mr_br2.json")}
COSTS = (0.002, 0.004, 0.008)


def blocks(x: pd.Series, k=20):
    lr = np.log1p(x.dropna().to_numpy())
    n = len(lr) // k
    return np.expm1(lr[: n * k].reshape(n, k).sum(1))


def tstat(b):
    return float(b.mean() / b.std(ddof=1) * np.sqrt(len(b))) if len(b) > 2 and b.std(ddof=1) > 0 else None


def hedged_blocks(eq, ueq):
    r, u = eq.pct_change(), ueq.pct_change()
    return blocks((r - u.reindex(r.index)).dropna())


def brief(eq, st):
    u, h = st["universe_eq"], st["hedged_universe"]
    return {"cagr": st["cagr"], "max_dd": st["max_dd"], "basket_cagr": u["cagr"], "vs_basket_cagr": h["cagr"],
            "vs_basket_t": h["t"], "excess_vs_index": st["excess_cagr_vs_index"], "turnover": st["avg_turnover"]}


def by_year(eq, ueq):
    r, u = eq.pct_change().dropna(), ueq.pct_change().dropna()
    y = pd.DataFrame({"book": r, "basket": u.reindex(r.index)}).groupby(r.index.year)
    t = y.apply(lambda g: (1 + g).prod() - 1)
    t["diff"] = t["book"] - t["basket"]
    return {int(k): {c: round(float(v[c]), 4) for c in t.columns} for k, v in t.iterrows()}


def contributors(trades):
    sgn = np.where(trades["side"] == "sell", 1.0, -1.0)
    return (trades.assign(p=sgn * trades["value"]).groupby("symbol")["p"].sum().sort_values(ascending=False))


res, hb_model, trials_this = {}, {}, []
for mk, (src, mr_path, dft_path, mr_json) in MARKETS.items():
    data = store.load(src)
    prices, index = data["prices"], data.get("index")
    prices = prices.assign(date=pd.to_datetime(prices["date"]))
    rows = pd.read_parquet(mr_path)
    rows["date"] = pd.to_datetime(rows["date"])
    dft = None
    if dft_path:
        dft = pd.read_parquet(dft_path, columns=["date", "symbol", "fwd_mid", "mom_12_1", "label_end",
                                                  "idx_above_ma200", "ret_1", "gap_1", "close", "fold"])
        dft["date"] = pd.to_datetime(dft["date"])
        lo, hi = max(rows["date"].min(), dft["date"].min()), min(rows["date"].max(), dft["date"].max())
        rows = rows[(rows["date"] >= lo) & (rows["date"] <= hi)].copy()
        dft = dft[(dft["date"] >= lo) & (dft["date"] <= hi)].copy()
    R = {"window": [str(rows["date"].min().date()), str(rows["date"].max().date())], "costs": {}}
    books = {"model": lambda c, r=rows: mr.book(r, prices, S, score="score", cost=c, index=index)}
    if dft is not None:
        books["default"] = lambda c, r=dft: simulate_ranked(r, prices, S, cost=c, index=index, keep_basket=True)
    keep = {}
    for c in COSTS:
        R["costs"][str(c)] = {}
        for name, fn in books.items():
            eq, tr, st = fn(c)
            R["costs"][str(c)][name] = brief(eq, st)
            if c == 0.004:
                keep[name] = (eq, tr, st)
    # calendar years, top-3 contributors removed (against the original basket)
    R["by_year"], R["without_top3"] = {}, {}
    for name, (eq, tr, st) in keep.items():
        ueq = st["universe_curve"]
        R["by_year"][name] = by_year(eq, ueq)
        con = contributors(tr)
        top3 = list(con.index[:3])
        src_rows = rows if name == "model" else dft
        r2 = src_rows[~src_rows["symbol"].isin(top3)]
        eq2, _, st2 = (mr.book(r2, prices, S, score="score", cost=0.004, index=index) if name == "model" else
                       simulate_ranked(r2, prices, S, cost=0.004, index=index, keep_basket=True))
        h2 = hedged(eq2, ueq.reindex(eq2.index).ffill(), fixed_beta=1.0)
        R["without_top3"][name] = {"removed": top3, "their_pnl_share": float(con.iloc[:3].sum() / con.sum()),
                                   "cagr": st2["cagr"], "max_dd": st2["max_dd"],
                                   "vs_original_basket_cagr": h2["cagr"], "vs_original_basket_t": h2["t"],
                                   "vs_own_basket_cagr": st2["hedged_universe"]["cagr"]}
    eq, _, st = keep["model"]
    hb_model[mk] = hedged_blocks(eq, st["universe_curve"])
    # wider books (top 20 / top 30, model and 12-1 momentum) were tried too: they count as trials
    for n in (20, 30):
        for sc in ("score", "mom_12_1"):
            e, _, s2 = mr.book(rows, prices, S, score=sc, cost=0.004, index=index, n=n)
            b = hedged_blocks(e, s2["universe_curve"])
            trials_this.append(float(b.mean() / b.std(ddof=1)))
    R["model_vs_basket_blocks_t"] = tstat(hb_model.get(mk, np.array([]))) if mk in hb_model else None

    # ---- leak checks ----
    L = {}
    O = prices.pivot_table(index="date", columns="symbol", values="open", aggfunc="last")
    C = prices.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    cal = O.index
    nxt = pd.Series(cal[1:], index=cal[:-1])
    # outcome timing: fwd = open[t+22] / open[t+1] - 1 on the stock's own bars
    smp = rows.dropna(subset=["fwd"]).sample(2000, random_state=7)
    chk = []
    for d, sy, f in zip(smp["date"], smp["symbol"], smp["fwd"]):
        o = O[sy].dropna()
        i = o.index.searchsorted(d)
        if i + 22 < len(o) and o.index[i] == d:
            chk.append(abs(o.iloc[i + 22] / o.iloc[i + 1] - 1 - f) < 1e-6)
    L["fwd_matches_next_open_to_open"] = float(np.mean(chk)) if chk else None
    # purge: every training row's outcome ended before its test block
    fi = json.load(open(mr_json))["fold_info"]
    L["folds_purged"] = all(pd.Timestamp(f["train_last_label_end"]) < pd.Timestamp(f["test_start"]) for f in fi)
    L["folds"] = len(fi)
    # feature timing on the default rows: close and 1-day return are day t's own
    if dft is not None:
        s = dft.sample(3000, random_state=7)
        cl = np.array([C.at[d, sy] if sy in C and d in C.index else np.nan for d, sy in zip(s["date"], s["symbol"])])
        L["default_close_is_day_t"] = float(np.nanmean(np.isclose(cl, s["close"], rtol=1e-6)))
        prev = C.shift(1)
        r1 = np.array([np.log(C.at[d, sy] / prev.at[d, sy]) if sy in C else np.nan
                       for d, sy in zip(s["date"], s["symbol"])])
        ok = np.isfinite(r1) & np.isfinite(s["ret_1"].to_numpy())
        L["default_ret1_is_close_t_over_close_t-1"] = float(np.mean(np.isclose(r1[ok], s["ret_1"].to_numpy()[ok],
                                                                             atol=1e-6)))
    # overnight gap after the decision (close t -> open t+1, never traded on) vs the traded window: a score that
    # predicts the untradeable gap far better than the month would point to a timing leak
    d21 = sorted(rows["date"].unique())[::21]
    ics_gap, ics_fwd = [], []
    for d in d21:
        if d not in nxt.index:
            continue
        g = rows[rows["date"] == d].set_index("symbol")
        syms = [x for x in g.index if x in O.columns]
        gap = O.loc[nxt[d], syms] / C.loc[d, syms] - 1
        sc = g.loc[syms, "score"]
        ok = gap.notna() & sc.notna()
        if ok.sum() > 10:
            ics_gap.append(sc[ok].rank().corr(gap[ok].rank()))
            f = g.loc[syms, "fwd"]
            ok2 = f.notna() & sc.notna()
            ics_fwd.append(sc[ok2].rank().corr(f[ok2].rank()))
    L["ic_overnight_gap_after_decision"] = float(np.nanmean(ics_gap))
    L["ic_next_21d_traded"] = float(np.nanmean(ics_fwd))
    # next-open availability: top-10 names on a decision date with no bar the next day (the engine skips them and
    # buys the next name: it uses tomorrow's bar to know a stock halted)
    dec = []
    pos = {d: i for i, d in enumerate(cal)}
    for d in sorted(rows["date"].unique()):
        if d in pos and (not dec or pos[d] - pos[dec[-1]] >= 21):
            dec.append(d)
    miss = tot = 0
    for d in dec:
        if d not in nxt.index:
            continue
        top = rows[rows["date"] == d].nlargest(10, "score")["symbol"]
        o = O.loc[nxt[d]].reindex(top)
        miss += int((~(o > 0)).sum())
        tot += len(top)
    L["top10_without_next_open"] = {"skipped": miss, "picks": tot}
    # index-building bias: average of log returns vs log of average simple return, same universe
    u = rows[["date", "symbol"]]
    lr = np.log(C).diff().clip(-0.25, 0.25)
    m = u.assign(r=lr.stack().reindex(pd.MultiIndex.from_frame(u)).to_numpy())
    g = m.dropna().groupby("date")["r"]
    gap_d = np.log1p(g.apply(lambda x: np.expm1(x).mean())) - g.mean()
    L["index_log_mean_bias_per_year"] = float(gap_d.mean() * 252)
    R["leak_checks"] = L
    res[mk] = R
    print(f"[{mk}] done ({time.time() - t0:.0f}s) {json.dumps(R['costs']['0.004'], default=float)}", flush=True)

# deflated Sharpe with every ranked-book version tried
earlier, seen = [], set()
for f in sorted(glob.glob("reports/compare/*.json") + glob.glob("/home/user/confidence-engine/reports/compare/*.json")
                + glob.glob("/home/user/wt/*/reports/compare/*.json")):
    nm = f.rsplit("/", 1)[-1]
    if nm.startswith("mr_") or nm.startswith("final_") or nm in seen:
        continue
    seen.add(nm)
    try:
        h = (json.load(open(f)).get("ranked_portfolio") or {}).get("hedged_universe") or {}
    except Exception:
        continue
    if h.get("sharpe") is not None:
        ppy = 240 if ("_in" in nm or "nse" in nm) else 252
        earlier.append(h["sharpe"] / np.sqrt(ppy / 20))
mr_trials = []
for f in ("mr_in", "mr_us_pit", "mr_br", "mr_br2"):
    bk = json.load(open(f"reports/compare/{f}.json"))["books"]["cost_0.004"]
    for name in ("model", "momentum_12_1"):
        d, b = pd.Series(bk[name]["daily"]), pd.Series(bk[name]["basket_daily"])
        x = (d - b.reindex(d.index)).dropna().to_numpy()   # simple sums: one early Brazil run has a -100%+ day
        x = x[: len(x) // 20 * 20].reshape(-1, 20).sum(1)
        mr_trials.append(float(x.mean() / x.std(ddof=1)))
trials = earlier + mr_trials + trials_this
res["deflated_sharpe"] = {"n_trials": len(trials), "earlier": len(earlier), "monthly_rank_runs": len(mr_trials),
                          "wider_books": len(trials_this),
                          **{mk: deflated_sharpe(hb_model[mk], trials) for mk in hb_model},
                          "pooled": deflated_sharpe(np.concatenate(list(hb_model.values())), trials),
                          "pooled_t": tstat(np.concatenate(list(hb_model.values())))}
# sensitivity: portfolio variants tried on saved rows whose Sharpe was not kept (factor blends, FIP, leads,
# placebos) are not in the list; the luck bar if the true count were 80, same spread of Sharpe ratios
srs = np.asarray([x for x in trials if np.isfinite(x)])
pooled = np.concatenate(list(hb_model.values()))
res["deflated_sharpe"]["pooled_if_80_trials"] = probabilistic_sharpe(pooled, expected_max_sharpe(80, float(srs.var(ddof=1))))
res["seconds"] = round(time.time() - t0)
json.dump(res, open(out, "w"), indent=1, default=float)
print(json.dumps(res["deflated_sharpe"], indent=1, default=float))
print(f"done ({time.time() - t0:.0f}s)")
