"""Ranked paper portfolio: hold the top-ranked stocks by the model's return prediction (research only, no orders).

Every ``every`` trading days, on decision date t, stocks in the out-of-sample rows are ranked by ``score`` (default
the predicted forward return ``fwd_mid``). Target holdings are the top ``n``; a stock already held is kept while it
still ranks within the top ``buffer`` x n (to cut turnover), and the remaining slots are filled from the top. Targets
are equal weight. All trades happen at the open of t+1, so nothing known after the close of t is used: a target that
has no bar at that open (halted, delisted) is not swapped for the next name; its share stays in cash until the next
rebalance.

Positions are marked to market at each close; a stock with no bar on a day keeps its last close. A held stock whose
bars end before the data does (delisted / stopped trading) is sold at its last close and the cash waits for the next
rebalance. Costs: half the round trip on every traded amount (sell and buy), so a replaced name pays a full round
trip; the book is liquidated (half cost) on the last day so the initial buy is charged as a round trip too.

The same engine runs an equal-weight portfolio of the whole universe, rebalanced on the same dates with the same
costs, and the index benchmark is read when given.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ce.backtest.portfolio import cagr, max_drawdown


def _stats(eq: pd.Series, capital: float) -> dict:
    if eq.empty:
        return {"total_return": None, "cagr": None, "max_dd": None}
    return {"total_return": float(eq.iloc[-1] / capital - 1), "cagr": cagr(eq), "max_dd": max_drawdown(eq)}


def _engine(dates, syms, O, C, last_bar, plan, capital: float, cost: float):
    """Daily book. plan: {exec_pos: callable(held_cols:set) -> list[col]} decided on the day before exec_pos.
    O / C: T x N opens / forward-filled closes (NaN before the first bar). last_bar[j]: last row with a real close."""
    T, N = C.shape
    h = cost / 2
    sh = np.zeros(N)
    cash = float(capital)
    eq = np.full(T, np.nan)
    trades: list[dict] = []
    turns: list[float] = []
    replaced: list[int] = []
    end = T - 1

    def trade(t, j, d_val, px, reason):
        trades.append({"date": dates[t], "symbol": syms[j], "side": "buy" if d_val > 0 else "sell", "price": float(px),
                       "value": float(abs(d_val)), "cost": float(abs(d_val) * h), "reason": reason})

    for t in range(T):
        if t in plan:
            held = set(np.flatnonzero(sh > 0).tolist())
            out = plan[t](held)
            wmap = out[1] if isinstance(out, tuple) else {}
            tgt = [j for j in (out[0] if isinstance(out, tuple) else out)]
            px = np.where(np.isfinite(O[t]), O[t], C[t - 1] if t > 0 else O[t])
            px = np.where(np.isfinite(px), px, 0.0)
            cur = sh * px
            E = cash + cur.sum()
            want = np.zeros(N)
            # a holding with no bar today cannot be traded: it stays as it is, at its last price
            stuck = (~(np.isfinite(O[t]) & (O[t] > 0))) & (sh > 0)
            tgt = [j for j in tgt if not stuck[j]]
            # a target with no bar today cannot be bought: its share waits in cash until the next rebalance (the
            # choice was made at the last close, when nobody knew it would not open)
            nofill = [j for j in tgt if not (np.isfinite(O[t, j]) and O[t, j] > 0)]
            Efree = E - cur[stuck].sum()
            if tgt and Efree > 0:
                w = np.array([wmap.get(j, 1.0) for j in tgt], float)
                w = w / w.sum() if np.isfinite(w).all() and w.sum() > 0 else np.full(len(tgt), 1.0 / len(tgt))
                Enet = Efree
                for _ in range(6):  # cost depends on the trades, which depend on equity after cost: fixed point
                    want[:] = 0.0
                    want[tgt] = Enet * w
                    want[nofill] = 0.0
                    want[stuck] = cur[stuck]
                    Enet = Efree - h * np.abs(want - cur).sum()
                want[:] = 0.0
                want[tgt] = Enet * w
                want[nofill] = 0.0
            want[stuck] = cur[stuck]
            d = want - cur
            moved = np.flatnonzero(np.abs(d) > 1e-9 * max(E, 1.0))
            for j in moved:
                trade(t, j, d[j], px[j], "rebalance")
            tc = h * np.abs(d).sum()
            turns.append(float(0.5 * np.abs(d).sum() / E) if E > 0 else 0.0)
            replaced.append(len(set(tgt) - set(nofill) - held))
            cash = E - want.sum() - tc
            with np.errstate(divide="ignore", invalid="ignore"):
                sh = np.where(want > 0, want / np.where(px > 0, px, np.nan), 0.0)
            sh = np.nan_to_num(sh)
        # stopped trading: sell at the last close on record
        gone = np.flatnonzero((sh > 0) & (last_bar == t) & (t < end))
        for j in gone:
            v = sh[j] * C[t, j]
            trade(t, j, -v, C[t, j], "delisted")
            cash += v * (1 - h)
            sh[j] = 0.0
        val = np.nansum(sh * C[t])
        if t == end and val > 0:  # liquidate so every buy pays a full round trip
            for j in np.flatnonzero(sh > 0):
                trade(t, j, -sh[j] * C[t, j], C[t, j], "final")
            eq[t] = cash + val * (1 - h)
        else:
            eq[t] = cash + val
    return (pd.Series(eq, index=pd.DatetimeIndex(dates), name="equity"), pd.DataFrame(trades), turns, replaced)


def parse_blend(spec: str) -> list[tuple[str, int, float]]:
    """"mom_12_1,-vol_250*0.5" -> [("mom_12_1", 1, 1.0), ("vol_250", -1, 0.5)]. Zero weights are dropped."""
    out = []
    for tok in str(spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        sign = -1 if tok.startswith("-") else 1
        tok = tok.lstrip("+-").strip()
        name, _, w = tok.partition("*")
        w = float(w) if w.strip() else 1.0
        if name.strip() and w > 0:
            out.append((name.strip(), sign, w))
    return out


def simulate_ranked(oos: pd.DataFrame, prices: pd.DataFrame, s, score: str = "fwd_mid", n: int | None = None,
                    every: int | None = None, buffer: float | None = None, cost: float | None = None,
                    index: pd.Series | pd.DataFrame | None = None, regime: bool | str | None = None,
                    weight: str | None = None, sector_cap: int | None = None, blend: str | None = None,
                    min_coverage: float | None = None, keep_basket: bool = False) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Top-n by ``score``, rebalanced every ``every`` trading days with a hold buffer. Returns (daily equity starting
    at s.capital, trades, stats). ``index``: optional benchmark closes (Series by date, or frame with date/close).
    ``regime`` (setting ``rank_regime``): at a rebalance where the oos rows say the index closed below its 200-day
    average (column idx_above_ma200, known at that close), hold cash instead of stocks until the next rebalance;
    ``regime="learned"`` does so only when, in windows already finished, the equal-weight basket lost money after such
    dates. ``blend`` (setting ``rank_blend``): comma-separated columns, each optionally prefixed by "-" (lower is
    better) and suffixed by "*weight", e.g. ``"mom_12_1,-vol_250"``; rank by the weighted average of the date's
    percentile ranks of ``score`` (weight 1) and those columns instead of by ``score`` alone. A price factor from
    ``ce.features.factors`` that the rows lack is computed from ``prices`` (and ``index``); other missing columns are
    dropped; "" turns it off.
    ``weight="inv_vol"`` weights holdings by 1 / vol_20 instead of equally; ``sector_cap`` > 0 holds at most that many
    names per known sector. ``min_coverage`` (setting ``rank_min_coverage``): a date counts as a decision date only if at
    least this share of the typical number of scored names (median over the dates up to it) has a score, so the end of
    the research window (only stocks
    that stopped trading are left) is not traded. All of these use only values known at the decision close.
    ``keep_basket``: also return the equal-weight basket's daily equity curve as ``stats["universe_curve"]``."""
    n = int(n if n is not None else getattr(s, "rank_n", 10))
    every = int(every if every is not None else getattr(s, "rank_every", 20))
    buffer = float(buffer if buffer is not None else getattr(s, "rank_buffer", 2.0))
    cost = float(cost if cost is not None else s.cost_round_trip)
    capital = float(s.capital)
    keep_k = max(n, int(math.floor(buffer * n + 1e-9)))
    empty = (pd.Series(dtype=float, name="equity"), pd.DataFrame(), {"n_rebalances": 0})

    regime = regime if regime is not None else getattr(s, "rank_regime", False)
    learned = regime == "learned"
    regime = bool(regime)
    weight = str(weight if weight is not None else getattr(s, "rank_weight", "equal"))
    sector_cap = int(sector_cap if sector_cap is not None else getattr(s, "rank_sector_cap", 0) or 0)
    risk_off: set = set()
    if regime and "idx_above_ma200" in oos:
        rg = oos.assign(date=pd.to_datetime(oos["date"])).groupby("date")["idx_above_ma200"].first()
        risk_off = set(rg.index[rg.fillna(1).astype(float) < 0.5])
    blend = str(blend if blend is not None else getattr(s, "rank_blend", "") or "")
    terms = [t for t in parse_blend(blend) if t[0] != score]
    if terms:
        from ce.features.factors import FACTOR_COLS, add_price_factors
        need = [c for c, _, _ in terms if c not in oos and c in FACTOR_COLS]
        if need:  # price factors are computed from the prices known at each row's close
            oos = add_price_factors(oos, prices, index, cols=need)
        terms = [t for t in terms if t[0] in oos]
    if terms and score in oos:
        g = oos.assign(_d=pd.to_datetime(oos["date"])).groupby("_d")
        acc = g[score].rank(pct=True).to_numpy(float)
        tot = 1.0
        for c, sign, w in terms:
            acc = acc + w * g[c].rank(pct=True, ascending=sign > 0).to_numpy(float)
            tot += w
        oos = oos.assign(_blend=acc / tot)  # NaN wherever the score or any blended column is missing
        blend = ",".join(f"{'-' if sg < 0 else ''}{c}" + (f"*{w:g}" if w != 1 else "") for c, sg, w in terms)
        score_name, score = score, "_blend"
    else:
        blend, score_name = "", score
    extra = [c for c in (["vol_20"] if weight == "inv_vol" else []) + (["sector"] if sector_cap > 0 else []) if c in oos]
    o = oos[["date", "symbol", score] + extra].dropna(subset=[score])
    if o.empty or prices.empty:
        return empty
    o = o.assign(date=pd.to_datetime(o["date"])).groupby(["date", "symbol"], as_index=False).last()
    cov = float(min_coverage if min_coverage is not None else getattr(s, "rank_min_coverage", 0.0))
    cnt = o.groupby("date").size()
    # typical count = the median over dates up to and including this one (a whole-period median would let a universe
    # that grows later decide which early dates are traded: a look-ahead)
    thin = cnt.index[cnt < cov * cnt.expanding().median()] if cov > 0 else cnt.index[:0]
    o = o[~o["date"].isin(thin)]
    if o.empty:
        return empty
    p = prices.assign(date=pd.to_datetime(prices["date"]))
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    d0 = o["date"].min()
    cal = cal[cal >= d0]
    pos = {d: i for i, d in enumerate(cal)}
    odates = [d for d in sorted(o["date"].unique()) if d in pos]
    dec = []
    for d in odates:  # every `every` trading days on the price calendar
        if not dec or pos[d] - pos[dec[-1]] >= every:
            dec.append(d)
    dec = [d for d in dec if pos[d] + 1 < len(cal)]
    if not dec:
        return empty
    last = min(len(cal) - 1, pos[dec[-1]] + every)
    if "label_end" in oos and pd.to_datetime(oos["label_end"]).notna().any():
        # never mark the book past the last day any out-of-sample outcome reaches: beyond it lies the locked holdout
        last = min(last, int(cal.searchsorted(pd.to_datetime(oos["label_end"]).max(), side="right")) - 1)
    if last <= pos[dec[0]]:
        return empty
    dec = [d for d in dec if pos[d] + 1 <= last]
    cal = cal[: last + 1]
    syms = sorted(set(o["symbol"].unique()) & set(p["symbol"].unique()))
    col = {sy: j for j, sy in enumerate(syms)}
    p = p[p["symbol"].isin(col) & (p["date"] <= cal[-1])]
    O = p.pivot_table(index="date", columns="symbol", values="open", aggfunc="last").reindex(index=cal, columns=syms)
    Craw = p.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").reindex(index=cal, columns=syms)
    has = Craw.notna().to_numpy()
    last_bar = np.where(has.any(0), len(cal) - 1 - np.argmax(has[::-1], axis=0), -1)
    O, C = O.to_numpy(float), Craw.ffill().to_numpy(float)

    od = o[o["date"].isin(dec)].sort_values(["date", score], ascending=[True, False], kind="mergesort")
    ranks = {d: g["symbol"].tolist() for d, g in od.groupby("date")}
    inv_vol = ({(d, col[sy]): 1.0 / v for d, sy, v in zip(od["date"], od["symbol"], od["vol_20"])
                if sy in col and np.isfinite(v) and v > 0} if "vol_20" in od else {})
    sect = ({(d, col[sy]): sc for d, sy, sc in zip(od["date"], od["symbol"], od["sector"])
             if sy in col and isinstance(sc, str) and sc != "UNKNOWN"} if "sector" in od else {})

    if learned and risk_off:
        # keep only the risk-off dates on which past evidence says cash beat the basket: the equal-weight basket's
        # return from the open after each earlier risk-off decision to the open after the next decision, using only
        # windows that ended (next-open known) before the current decision's close
        fwd = {}
        for a, b in zip(dec[:-1], dec[1:]):
            ea, eb = pos[a] + 1, pos[b] + 1
            r = O[eb] / O[ea] - 1
            r = r[np.isfinite(r)]
            fwd[a] = (eb, float(r.mean()) if len(r) else np.nan)
        keep = set()
        for d in dec:
            if d not in risk_off:
                continue
            past = [v for a, (eb, v) in fwd.items() if a in risk_off and eb <= pos[d] and np.isfinite(v)]
            if past and np.mean(past) < 0:
                keep.add(d)
        risk_off = keep

    def eligible(d):  # ranked names, as known at the decision close (one that does not open next day stays in cash)
        return [col[sy] for sy in ranks.get(d, []) if sy in col]

    def top_plan(d):
        if d in risk_off:
            return lambda held: []

        def f(held):
            el = eligible(d)
            cnt: dict = {}

            def room(j):  # sector cap: at most sector_cap names per known sector
                if sector_cap <= 0 or (d, j) not in sect:
                    return True
                if cnt.get(sect[d, j], 0) >= sector_cap:
                    return False
                cnt[sect[d, j]] = cnt.get(sect[d, j], 0) + 1
                return True
            keep = [j for j in el[:keep_k] if j in held and room(j)][:n]
            rest = [j for j in el if j not in keep]
            pick = list(keep)
            for j in rest:
                if len(pick) >= n:
                    break
                if room(j):
                    pick.append(j)
            if weight == "inv_vol":
                return pick, {j: inv_vol.get((d, j), np.nan) for j in pick}
            return pick
        return f

    def all_plan(d):
        return lambda held: eligible(d)

    dates = list(cal)
    eq, trades, turns, repl = _engine(dates, syms, O, C, last_bar, {pos[d] + 1: top_plan(d) for d in dec}, capital, cost)
    ueq, _, uturns, _ = _engine(dates, syms, O, C, last_bar, {pos[d] + 1: all_plan(d) for d in dec}, capital, cost)
    first = pos[dec[0]]  # the curve starts on the first decision date, at capital
    eq, ueq = eq.iloc[first:], ueq.iloc[first:]

    st = {"score": score_name, "blend": blend, "n": n, "every": every, "buffer": buffer, "cost_round_trip": cost,
          "start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), **_stats(eq, capital),
          "n_rebalances": len(dec), "avg_turnover": float(np.mean(turns[1:])) if len(turns) > 1 else None,
          "avg_names_replaced": float(np.mean(repl[1:])) if len(repl) > 1 else None,
          "trades": int(len(trades)), "regime_filter": "learned" if learned else regime, "weight": weight,
          "sector_cap": sector_cap,
          "risk_off_rebalances": int(sum(d in risk_off for d in dec)), "thin_dates_skipped": int(len(thin))}
    u = _stats(ueq, capital)
    st["universe_eq"] = {**u, "avg_turnover": float(np.mean(uturns[1:])) if len(uturns) > 1 else None}
    st["excess_cagr_vs_universe"] = (st["cagr"] - u["cagr"]) if st["cagr"] is not None and u["cagr"] is not None else None
    st["hedged_universe"] = hedged(eq, ueq, fixed_beta=1.0)
    if keep_basket:
        st["universe_curve"] = ueq
    st["index"], st["excess_cagr_vs_index"], st["hedged_index"] = None, None, None
    if index is not None:
        ix = index.set_index("date")["close"] if isinstance(index, pd.DataFrame) else index
        ix = ix.copy()
        ix.index = pd.to_datetime(ix.index)
        b = ix.sort_index().reindex(eq.index).ffill().dropna()
        if len(b) > 1:
            b = b / b.iloc[0] * capital
            st["index"] = _stats(b, capital)
            st["excess_cagr_vs_index"] = st["cagr"] - st["index"]["cagr"]
            st.update(risk_split(eq, b))
            st["hedged_index"] = hedged(eq, b, lookback=s.hedge_lookback)
    return eq, trades, st


def periods_per_year(idx, default: float = 252.0) -> float:
    """Bars per calendar year in a dated index (the NSE mirror has ~240, US data ~252); ``default`` if undated."""
    if not isinstance(idx, pd.DatetimeIndex) or len(idx) < 2:
        return default
    yrs = (idx[-1] - idx[0]).days / 365.25
    return float((len(idx) - 1) / yrs) if yrs > 0 else default


def risk_split(eq: pd.Series, bench: pd.Series) -> dict:
    """How much of the return is extra market risk (beta) and how much is stock picking (alpha, with a t-stat on
    daily residual returns). A CAGR above the index with alpha near zero means the beat came from taking more risk."""
    r = eq.pct_change()
    m = bench.reindex(eq.index).ffill().pct_change()
    d = pd.concat([r, m], axis=1).dropna()
    if len(d) < 60 or d.iloc[:, 1].var() == 0:
        return {"beta": None, "alpha_per_year": None, "alpha_t": None, "vol": None, "index_vol": None}
    r, m = d.iloc[:, 0], d.iloc[:, 1]
    ppy = periods_per_year(eq.index)
    beta = float(np.cov(r, m)[0, 1] / m.var())
    res = r - beta * m
    return {"beta": beta, "alpha_per_year": float(res.mean() * ppy), "alpha_t": float(res.mean() / res.std() * np.sqrt(len(res))),
            "vol": float(r.std() * np.sqrt(ppy)), "index_vol": float(m.std() * np.sqrt(ppy))}


def hedged(eq: pd.Series, bench: pd.Series, lookback: int = 250, fixed_beta: float | None = None) -> dict:
    """Market-neutral test: the portfolio's daily return minus beta times the benchmark's, where beta is estimated
    only from the previous ``lookback`` days (no look-ahead) unless ``fixed_beta`` is given (1.0 against an
    equal-weight basket of the same stocks). What is left is stock-picking skill. Hedge costs are not charged, so this
    is an upper bound. t uses non-overlapping 20-day blocks so it is not inflated by daily noise clustering."""
    r = eq.pct_change()
    m = bench.reindex(eq.index).ffill().pct_change()
    d = pd.concat([r.rename("r"), m.rename("m")], axis=1).dropna()
    empty = {"cagr": None, "vol": None, "sharpe": None, "t": None, "max_dd": None, "avg_beta": None, "days": 0}
    if len(d) < 60:
        return empty
    if fixed_beta is None:
        cov = d["r"].rolling(lookback, min_periods=60).cov(d["m"])
        beta = (cov / d["m"].rolling(lookback, min_periods=60).var()).shift(1)
    else:
        beta = pd.Series(fixed_beta, index=d.index)
    h = (d["r"] - beta * d["m"]).dropna()
    if len(h) < 60:
        return empty
    curve = (1 + h).cumprod()
    # whole 20-day blocks only: a short trailing block (e.g. 11 days of a 231-day window) would count as a full
    # observation with about half the mean and variance and bias t
    nb = len(h) // 20
    blocks = np.log1p(h.iloc[: nb * 20]).groupby(np.arange(nb * 20) // 20).sum()
    t = float(blocks.mean() / blocks.std(ddof=1) * np.sqrt(len(blocks))) if len(blocks) > 2 and blocks.std() > 0 else None
    ppy = periods_per_year(eq.index)
    vol = float(h.std() * np.sqrt(ppy))
    return {"cagr": float(curve.iloc[-1] ** (ppy / len(h)) - 1), "vol": vol,
            "sharpe": float(h.mean() * ppy / vol) if vol > 0 else None, "t": t,
            "max_dd": float((curve / curve.cummax() - 1).min()), "avg_beta": float(beta.reindex(h.index).mean()),
            "days": int(len(h))}
