"""One self-contained, phone-friendly HTML page for a non-expert: per market (one tab each, India and US) the
date of the prices used, today's top 10 picks as plain cards (Strong / Watch / Skip), an honest "How it has done"
scoreboard from the backtest and the paper ledger, and a short "How to use this" box. Technical numbers sit behind
"Details" toggles.

`ce page` writes reports/today.html from the latest nightly cards and the latest backtest reports. The nightly job
calls it too, so the page is rebuilt every trading day. Static HTML: no scripts, no outside fonts, works offline.

Research only. Not investment advice.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ce.config import DISCLAIMER
from ce.risk import plan as risk_plan


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def scoreboard(rep: dict | None) -> dict | None:
    if not rep:
        return None
    lv = rep.get("levels", {})
    pf = (rep.get("portfolio") or {}).get("HIGH") or {}
    curve = pf.get("curve") or []
    step = max(1, len(curve) // 160)
    curve = [c for i, c in enumerate(curve) if i % step == 0 or i == len(curve) - 1]
    cal = (rep.get("calibration") or {}).get("table") or []
    gate = rep.get("gate") or {}
    return {
        "period": rep.get("period"), "source": rep.get("source"),
        "high": {k: _num((lv.get("HIGH") or {}).get(k)) for k in ("n", "hit_rate", "avg_R", "avg_ret_net", "avg_hold_days")},
        "low": {k: _num((lv.get("LOW") or {}).get(k)) for k in ("n", "hit_rate", "avg_R", "avg_ret_net")},
        "none": {k: _num((lv.get("NO TRADE") or {}).get(k)) for k in ("n", "hit_rate", "avg_R")},
        "high_ci": (lv.get("HIGH") or {}).get("hit_ci"),
        "ece": _num((rep.get("calibration") or {}).get("ece_pp")),
        "calib": [{"p": _num(r["mean_pred"]), "h": _num(r["hit_rate"]), "n": int(r["n"])} for r in cal],
        "pf": {k: _num(pf.get(k)) for k in ("total_return", "cagr", "max_dd", "trades", "hit_rate", "bench_total_return",
                                            "bench_cagr", "bench_max_dd")},
        "curve": [[str(c[0]), _num(c[1]), _num(c[2])] for c in curve],
        "gate": {k: v for k, v in (gate.get("v1.0") or {}).items()},
        "gate_pass": bool(gate.get("v1.0_pass")),
        "gate11": {k: v for k, v in (gate.get("v1.1") or {}).items()},
        "gate11_pass": bool(gate.get("v1.1_pass")),
        "cost": _num((rep.get("settings") or {}).get("cost_round_trip")),
        "breakeven": _num(np.nanmedian([f.get("breakeven", np.nan) for f in rep.get("folds", [])])) if rep.get("folds") else None,
    }


def payload(cards: pd.DataFrame | list | None, rep: dict | None, as_of: str | None, source: str = "",
            note: str = "") -> dict:
    if isinstance(cards, pd.DataFrame):
        cards = cards.to_dict("records")
    keep = ("symbol", "level", "odds", "entry_zone", "stop", "target", "holding_days", "why", "checks_agree",
            "checks_active", "results_due_soon", "vix_pause", "close", "range_20d_80pct", "model_trained_until",
            "path_odds", "atr", "decision_date")
    order = {"HIGH": 0, "LOW": 1, "NO TRADE": 2}
    cs = [{k: c.get(k) for k in keep} for c in (cards or [])]
    cs.sort(key=lambda c: (order.get(c.get("level"), 3), -(c.get("odds") or 0)))
    return {"as_of": as_of, "source": source, "note": note, "disclaimer": DISCLAIMER, "cards": cs,
            "score": scoreboard(rep)}


def page(markets: list[dict], built: str | None = None, sip: dict | None = None, watch: dict | None = None) -> dict:
    """The whole page: one entry per market (each made by ``payload`` plus its name, currency, ranked list and paper
    record). ``built``: the date the page was made, so the page can say how old the prices are. ``sip``: the
    "Monthly investing (SIP)" tab (``ce.plans.sip.plan_payload``), shown last when given."""
    import datetime as _dt

    out = {"markets": markets, "disclaimer": DISCLAIMER, "built": built or str(_dt.date.today())}
    if sip:
        out["sip"] = sip
    if watch:
        out["watch"] = watch
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Plain words for the main view. The page is built here in Python as static HTML (no scripts, no outside fonts), so it
# works offline, on any phone, and can be checked by tests. Anything technical goes inside a <details> toggle.

NOTICE = "Research only, not investment advice. Paper trading only."
LABELS = {"HIGH": "Strong", "LOW": "Watch", "NO TRADE": "Skip"}
LABEL_MEANING = {"Strong": "The best odds today and most checks agree. Still a bet: many of these lose.",
                 "Watch": "Odds only just above break-even. Most people would wait.",
                 "Skip": "Odds too low. No trade."}
BANNED = re.compile(r"guarantee|sure[\s-]*shot|buy\s+now|risk[\s-]*free|can'?t\s+lose", re.I)
JARGON = re.compile(r"\bATR\b|R-multiple|\bAUC\b|\bECE\b|\bCAGR\b|[+\-−]?\d+(?:\.\d+)?R\b|\bt\s*=")
STALE_DAYS = 4          # calendar days between the price date and the page date before the page warns
TOP_N = 10


def plain_label(level: str | None) -> str:
    """HIGH / LOW / NO TRADE as the page says them: Strong / Watch / Skip (anything unknown is Skip)."""
    return LABELS.get(str(level or "").upper().replace("_", " ").strip(), "Skip")


def odds_text(p) -> str:
    p = _num(p)
    return "odds not known" if p is None else f"about {int(round(min(max(p, 0.0), 1.0) * 100))} in 100"


def plain_reason(why) -> str:
    """The engine's own one-line reason, kept only if it is free of banned words and jargon."""
    w = " ".join(str(why or "").split())
    if not w or BANNED.search(w):
        return "No reason given."
    return "The reasons use technical terms; open Details." if JARGON.search(w) else w


def _date(s):
    try:
        return pd.Timestamp(str(s)[:10])
    except (ValueError, TypeError):
        return None


def _day(s) -> str:
    d = _date(s) if s else None
    return f"{d:%a} {d.day} {d:%b %Y}" if d is not None else "an unknown date"


def stale_days(as_of, built) -> int | None:
    a, b = (_date(as_of) if as_of else None), (_date(built) if built else None)
    return None if a is None or b is None else int((b - a).days)


def _group(n: int, indian: bool) -> str:
    s = str(n)
    if not indian or len(s) <= 3:
        return f"{n:,}"
    head, parts = s[:-3], []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts) + "," + s[-3:]


def _money(x, cur: str = "", locale: str = "en-US") -> str:
    v = _num(x)
    if v is None:
        return "n/a"
    w, f = f"{abs(v):.2f}".split(".")
    return ("−" if v < 0 else "") + f"{cur}{_group(int(w), locale == 'en-IN')}.{f}"


def _pct(x, d: int = 0, sign: bool = False) -> str:
    v = _num(x)
    if v is None:
        return "n/a"
    s = f"{abs(v) * 100:.{d}f}%"
    return ("−" if v < 0 and s.strip("0.%") else ("+" if sign and v > 0 else "")) + s


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def verdict(m: dict) -> tuple[str, bool]:
    """One honest plain sentence on whether the market's tests beat simply holding the index, and whether that counts
    as an edge (True only when both the daily picks and the top 10 list beat the index, by more than luck usually
    gives)."""
    S, R = m.get("score") or {}, m.get("rank_test") or {}
    pf, bench = S.get("pf") or {}, _bench(m)
    rb_idx = _num(R.get("index_cagr"))
    pc, pb, rc = _num(pf.get("cagr")), _num(pf.get("bench_cagr")), _num(R.get("cagr"))
    rb = rb_idx if rb_idx is not None else _num(R.get("basket_cagr"))
    rdd = _num(R.get("index_max_dd")) if rb_idx is not None else _num(R.get("basket_max_dd"))
    if pc is None and rc is None:
        return ("There is no test on past prices for this market yet, so there is no evidence that it works.", False)
    picks = pc is not None and pb is not None and pc > pb
    lst = rc is not None and rb is not None and rc > rb
    t = _num(R.get("alpha_t"))
    luck = t is None or abs(t) < 2
    if not picks and not lst:
        return (f"So far this has not beaten simply holding {bench}. Use it to learn, not to make money.", False)
    if lst and not picks:
        harder = rdd is not None and (_num(R.get("max_dd")) or 0) < rdd
        tail = ("but the gap is small enough to be luck" if luck else "but past results do not promise future ones")
        tail += ", and it fell harder at its worst." if harder else "."
        head = ("No daily picks were tested here. " if pc is None else
                f"The daily picks have not beaten simply holding {bench}. ")
        return (f"{head}The top 10 list did better on past prices ({_pct(rc, 1)} a year against {_pct(rb, 1)} for "
                f"{bench}), {tail}"), False
    if picks and not lst:
        return (f"On past prices the daily picks did better than simply holding {bench} ({_pct(pc, 1)} a year "
                f"against {_pct(pb, 1)}), but the top 10 list did not. Past results do not promise future ones."), False
    return (f"On past prices both the picks and the top 10 list did better than simply holding {bench}. Past "
            "results do not promise future ones, and the live paper record is still short."), not luck


def _bench(m: dict) -> str:
    """The market's benchmark as it reads after "simply holding": "the Nifty 50", or "all stocks equally"."""
    b = str(m.get("bench") or "index")
    return b if b.lower().startswith(("all ", "the ")) else f"the {b}"


def _tile(value: str, label: str, bad: bool = False) -> str:
    return f'<div class="tile{" bad" if bad else ""}"><b>{_e(value)}</b><span>{_e(label)}</span></div>'


def _pick(i: int, c: dict, m: dict) -> str:
    cur, loc = m.get("currency") or "", m.get("locale") or "en-US"
    money = lambda x: _money(x, cur, loc)
    lab = plain_label(c.get("level"))
    ez = c.get("entry_zone") or []
    zone = f"{money(ez[0])} to {money(ez[1])}" if len(ez) == 2 else "n/a"
    mid = (_num(ez[0]) + _num(ez[1])) / 2 if len(ez) == 2 and _num(ez[0]) and _num(ez[1]) else None
    dist = lambda v: f" ({_pct(_num(v) / mid - 1, 1, True)} from the middle of the entry zone)" if mid and _num(v) else ""
    flags = [f for f, on in (("Company results are due within days, so this is held back.", c.get("results_due_soon")),
                             ("The market is unusually jumpy, so new trades are paused.", c.get("vix_pause"))) if on]
    rng = c.get("range_20d_80pct") or []
    be = _num((m.get("score") or {}).get("breakeven"))
    why_raw = " ".join(str(c.get("why") or "").split())
    det = [f"<li>{_e(c.get('checks_agree') or 0)} of {_e(c.get('checks_active') or 0)} independent checks agree.</li>",
           f"<li>Last close: {money(c.get('close'))}.</li>",
           f"<li>Stop{_e(dist(c.get('stop')))}; target{_e(dist(c.get('target')))}.</li>",
           f"<li>Expected hold: {_e(str(c.get('holding_days') or 'up to 20 trading days').replace('-', ' to '))}.</li>"]
    if len(rng) == 2:
        det.append(f"<li>In 8 of 10 similar cases the price 20 days later was between {money(rng[0])} and "
                   f"{money(rng[1])}.</li>")
    if be:
        det.append(f"<li>About {int(round(be * 100))} in 100 is roughly break-even after costs, because a win is "
                   "about twice the size of a loss.</li>")
    if why_raw and not BANNED.search(why_raw) and JARGON.search(why_raw):
        det.append(f"<li>Engine's reasons: {_e(why_raw)}</li>")
    det.append(f"<li>Engine level: {_e(c.get('level') or 'NO TRADE')}.</li>")
    return (f'<article class="pick {lab}"><div class="top"><span class="sym"><span class="rk">{i}.</span> '
            f'{_e(c.get("symbol"))}</span><span class="badge {lab}">{lab}</span></div>'
            f'<p class="mean">{_e(LABEL_MEANING[lab])}</p>'
            f'<p class="odds"><b>Odds: {_e(odds_text(c.get("odds")))}</b> of reaching the target before the stop.</p>'
            f'<div class="lv"><div><span>Entry zone (next open)</span><b>{_e(zone)}</b></div>'
            f'<div><span>Stop (exit if it falls here)</span><b>{_e(money(c.get("stop")))}</b></div>'
            f'<div><span>Target (exit if it rises here)</span><b>{_e(money(c.get("target")))}</b></div></div>'
            f'<p class="why">{_e(plain_reason(c.get("why")))}</p>'
            + "".join(f'<p class="flag">{_e(f)}</p>' for f in flags) + _risk_plan(c, m)
            + f'<details><summary>Details</summary><ul>{"".join(det)}</ul></details></article>')


def _risk_plan(c: dict, m: dict) -> str:
    """The card's plain risk plan: fixed exits, the share count within the user's own loss limit (or how to set it),
    and the simulated odds with how reliable they were in past tests."""
    cur, loc = m.get("currency") or "", m.get("locale") or "en-US"
    money = lambda x: _money(x, cur, loc)
    r = risk_plan.as_settings(m.get("risk"))
    pl = risk_plan.plan_for_card(c, r)
    lab = plain_label(c.get("level"))
    out = [f'<div class="plan"><h4>Risk plan</h4><p>Exits fixed now, before any entry: stop {_e(money(pl["stop"]))}, '
           f'target {_e(money(pl["target"]))}, or the close after 20 trading days, whichever comes first.</p>']
    z = pl["size"]
    st = z.get("status")
    if lab == "Skip":
        out.append("<p>Skip: no trade, so no share count.</p>")
    elif st == "unset":
        out.append(f'<p class="set">{_e(risk_plan.UNSET_MSG)}</p>')
    elif st in ("ok", "capped"):
        out.append(f'<p class="size"><b>Paper size: at most {z["shares"]:,} share{"" if z["shares"] == 1 else "s"}</b> '
                   f'(about {_e(money(z["position"]))}, {_e(_pct(z["position_share"], 0))} of your account). If the stop '
                   f'is hit you lose about {_e(money(z["at_risk"]))} including costs; your limit is '
                   f'{_e(money(r.max_loss))}. Sized at the top of the entry zone.</p>')
        if st == "capped":
            out.append('<p class="flag">Your account size, not your loss limit, sets this number.</p>')
    elif st == "blocked_loss":
        out.append(f'<p class="flag">Too big for your limit: even 1 share would lose about '
                   f'{_e(money(z["loss_per_share"]))} at the stop, more than your {_e(money(r.max_loss))}. No trade.</p>')
    elif st == "blocked_account":
        out.append(f'<p class="flag">Too big for your account: 1 share costs about {_e(money(z["cost_per_share"]))}, '
                   f'more than your account size of {_e(money(r.account_size))}. No trade.</p>')
    else:
        out.append('<p class="flag">The levels on this card do not make sense (stop not below the entry). No trade.</p>')
    po = c.get("path_odds") or {}
    if _num(po.get("target_first")) is not None:
        out.append(f'<p>Simulated price paths, next 20 trading days: target first {_e(odds_text(po["target_first"]))}, '
                   f'stop first {_e(odds_text(po.get("stop_first")))}, neither {_e(odds_text(po.get("neither")))}.</p>'
                   f'<p class="rel">{_e(risk_plan.reliability_line(m.get("path_check"), _num(po["target_first"])))}</p>')
    else:
        out.append("<p>Simulated price paths: not available for this stock (too little price history).</p>")
    return "".join(out) + "</div>"


def _plan_lead(m: dict) -> str:
    """One line per market above the cards: the user's sizing settings and how reliable the path odds were."""
    cur, loc = m.get("currency") or "", m.get("locale") or "en-US"
    r = risk_plan.as_settings(m.get("risk"))
    if r.ready:
        s = (f"Share counts use your account size of {_money(r.account_size, cur, loc)} and a maximum loss of "
             f"{_money(r.max_loss, cur, loc)} per trade ({_pct(r.max_loss / r.account_size, 1)} of the account), "
             f"with {_pct(r.cost_round_trip, 1)} costs.")
    else:
        s = risk_plan.UNSET_MSG
    return (f'<p class="lead">{_e(s)} {_e("Odds check: " + risk_plan.reliability_line(m.get("path_check")))}</p>')


def _picks(m: dict) -> str:
    cards = list(m.get("cards") or [])[:TOP_N]
    if not cards:
        return ('<p class="empty"><b>No picks today.</b> The tool has nothing to show for this market from the latest '
                'prices. That is normal; check again after the next daily run.</p>')
    n = {lab: sum(plain_label(c.get("level")) == lab for c in cards) for lab in ("Strong", "Watch", "Skip")}
    if n["Strong"]:
        line = f"{n['Strong']} Strong today. Read each card before doing anything, even on paper."
    elif n["Watch"]:
        line = "No Strong picks today, only Watch. Most people would wait."
    else:
        line = ("Nothing is worth a trade today: all are Skip. That is normal. (The pretend account follows the separate "
                "top 10 list, not these cards, so it may still buy on pretend money today.)")
    return (f'<p class="count"><b>{n["Strong"]}</b> Strong · <b>{n["Watch"]}</b> Watch · <b>{n["Skip"]}</b> Skip</p>'
            f'<p class="lead">{_e(line)}</p>{_plan_lead(m)}<div class="picks">'
            + "".join(_pick(i + 1, c, m) for i, c in enumerate(cards)) + "</div>")


def _score(m: dict) -> str:
    S, R = m.get("score") or {}, m.get("rank_test") or {}
    bench = m.get("bench") or "index"
    text, edge = verdict(m)
    out = [f'<p class="verdict{"" if edge else " no"}">{_e(text)}</p>']
    if "survivor" in str(m.get("source") or "").lower():
        out.append('<p class="lead">Warning: the past prices for this market only include companies that are still '
                   "listed today. Companies that failed are missing, so these past results look better than they "
                   "really were.</p>")
    h, pf = S.get("high") or {}, S.get("pf") or {}
    be = _num(S.get("breakeven"))
    if S or R:
        per = S.get("period") or [R.get("start"), R.get("end")]
        yrs = [str(x)[:4] for x in per if x]
        out.append(f'<h3 class="past">{_e(PAST_LABEL)}: tested on past prices'
                   f'{" (" + yrs[0] + " to " + yrs[-1] + ")" if yrs else ""}, after costs</h3>'
                   + ('<p class="lead">These numbers come from a test on old prices.</p>' if m.get("historical") else
                      '<p class="lead">These numbers come from a test on old prices, not from the live record above.</p>')
                   + '<div class="tiles">')
        if h.get("n"):
            hit = _num(h.get("hit_rate"))
            out.append(_tile(odds_text(hit).replace("about ", "").capitalize() if hit is not None else "n/a",
                             f"Strong picks that reached the target first ({int(h['n']):,} picks"
                             + (f"; about {int(round(be * 100))} in 100 is needed to break even)" if be else ")"),
                             hit is not None and be is not None and hit < be))
            out.append(_tile(_pct(h.get("avg_ret_net"), 2, True), "average result per Strong pick, after costs",
                             (_num(h.get("avg_ret_net")) or 0) <= 0))
        if _num(pf.get("cagr")) is not None:
            out.append(_tile(_pct(pf.get("cagr"), 1, True) + " a year",
                             f"following every Strong pick, against {_pct(pf.get('bench_cagr'), 1, True)} a year "
                             f"for the {bench}", (_num(pf.get("cagr")) or 0) <= (_num(pf.get("bench_cagr")) or 0)))
        if _num(R.get("cagr")) is not None:
            out.append(_tile(_pct(R.get("cagr"), 1, True) + " a year",
                             f"the {R.get('label') or 'top 10 list (held 20 trading days)'}, against "
                             + (f"{_pct(R.get('index_cagr'), 1, True)} a year for the {bench}"
                                if _num(R.get("index_cagr")) is not None else
                                f"{_pct(R.get('basket_cagr'), 1, True)} a year for all stocks equally"),
                             _num(R.get("index_cagr")) is not None and _num(R["cagr"]) <= _num(R["index_cagr"])))
        dds = [(_num(pf.get("max_dd")), "following the Strong picks"), (_num(R.get("max_dd")), "the top 10 list")]
        dds = [d for d in dds if d[0] is not None]
        if dds:
            worst = min(dds)
            idx = _num(pf.get("bench_max_dd")) if worst[1].startswith("following") else _num(R.get("index_max_dd"))
            who = bench
            if idx is None and not worst[1].startswith("following") and _num(R.get("basket_max_dd")) is not None:
                idx, who = _num(R.get("basket_max_dd")), "all stocks equally"
            out.append(_tile(_pct(worst[0], 0), f"worst fall from a peak, {worst[1]}"
                             + (f" ({who}: {_pct(idx, 0)})" if idx is not None else ""),
                             idx is not None and worst[0] < idx))
        ntr = _num(pf.get("trades")) or _num(R.get("trades"))
        if ntr:
            out.append(_tile(f"{int(ntr):,}", "paper trades in the test"))
        out.append("</div>")
    return "".join(out)


def _cards_paper_text(m: dict) -> str:
    """The daily cards' own paper trades (HIGH and LOW), one plain line for Details."""
    P = m.get("paper") or {}
    T = P.get("trades") or {}
    if P:
        if T.get("resolved"):
            live = (f"{T['resolved']} paper trades have finished since the daily run began: {odds_text(T.get('hit_rate'))} "
                    f"reached the target first, average result {_pct(T.get('avg_ret_net'), 2, True)} after costs. ")
            live += "That is far too few to judge; it takes a few hundred." if T["resolved"] < 100 else ""
        elif T.get("open"):
            due = min([d for d in ((P.get("levels") or {}).get(lv, {}).get("first_due") for lv in ("HIGH", "LOW")) if d],
                      default=None)
            live = (f"No live paper trade has finished yet; {T['open']} still open"
                    + (f", the first due around {_day(due)}" if due else "") + ". It takes a few hundred finished "
                    "trades to judge the tool.")
        else:
            live = (f"No live paper trade yet: the {P.get('predictions') or 0} picks logged so far were all Skip, and "
                    "Skip picks are only scored as a yardstick. It takes a few hundred finished trades to judge the tool.")
    else:
        live = "No live paper record for this market yet."
    return live


def _more(m: dict) -> str:
    """Everything technical, behind one toggle."""
    S, R, P, K = m.get("score") or {}, m.get("rank_test") or {}, m.get("paper") or {}, m.get("ranked") or {}
    cur, loc = m.get("currency") or "", m.get("locale") or "en-US"
    parts = []
    if (K.get("top") or []):
        rows = "".join(f'<tr><td class="n">{_e(r.get("rank"))}</td><td><b>{_e(r.get("symbol"))}</b></td>'
                       f'<td class="n">{_e(_money(r.get("close"), cur, loc))}</td>'
                       f'<td class="n">{_e(_pct(r.get("exp_move_20d"), 1, True))}</td>'
                       f'<td class="n">{_e(_pct(r.get("mom_12_1"), 0, True))}</td></tr>' for r in K["top"])
        parts.append(f"<h4>The top 10 list to hold for {_e(K.get('hold_days') or 20)} trading days</h4>"
                     f"<p>Ranked at the close of {_e(_day(K.get('decision_date')))} by the model's expected 20-day "
                     "move blended with each stock's 12-month trend. Paper plan: equal amounts at the next open, "
                     "no stop or target, rank again after the hold.</p><div class=\"tw\"><table><thead><tr>"
                     '<th class="n">#</th><th>Stock</th><th class="n">Last close</th><th class="n">Expected 20-day '
                     f'move</th><th class="n">12-month trend</th></tr></thead><tbody>{rows}</tbody></table></div>')
    h, lo = S.get("high") or {}, S.get("low") or {}
    li = []
    if h.get("n"):
        ci = S.get("high_ci") or []
        li.append(f"Strong (HIGH): {int(h['n']):,} signals, hit rate {_pct(h.get('hit_rate'), 1)}"
                  + (f" (95% range {_pct(ci[0], 1)} to {_pct(ci[1], 1)})" if len(ci) == 2 else "")
                  + f", average {(_num(h.get('avg_R')) or 0):+.2f}R per trade (R = one stop distance), average hold "
                  f"{(_num(h.get('avg_hold_days')) or 0):.1f} days.")
    if lo.get("n"):
        li.append(f"Watch (LOW): {int(lo['n']):,} signals, hit rate {_pct(lo.get('hit_rate'), 1)}, average "
                  f"{(_num(lo.get('avg_R')) or 0):+.2f}R.")
    if S.get("ece") is not None:
        li.append(f"Odds honesty (calibration error, ECE): {S['ece']:.1f} points between promised and real odds.")
    if S.get("cost") is not None:
        li.append(f"Costs assumed: {_pct(S['cost'], 1)} per round trip.")
    if _num(R.get("alpha_t")) is not None:
        li.append(f"Top 10 list: alpha {_pct(R.get('alpha_per_year'), 1, True)} a year against the index, t = "
                  f"{R['alpha_t']:.1f} (under 2 is within what luck alone can produce); all stocks equally "
                  f"{_pct(R.get('basket_cagr'), 1, True)} a year.")
    gates = {"hit_rate_high>=55%": "Strong picks hit at least 55% of the time",
             "beats_nifty_after_costs": "Beats the index after costs", "drawdown_below_nifty": "Falls less than the index",
             "calibration_error<5pp": "Odds honest to within 5 points", "n_high>=30": "At least 30 Strong picks"}
    for k, v in (S.get("gate") or {}).items():
        li.append(f"Pass mark, {gates.get(k, k)}: {'pass' if v else 'fail'}.")
    if S.get("gate"):
        li.append("Overall pass mark: " + ("passed (still paper only)." if S.get("gate_pass") else "not passed. Keep paper trading."))
    T, Kr = P.get("trades") or {}, P.get("ranked") or {}
    if P:
        li.append("Daily picks (Strong and Watch cards) as paper trades: " + _cards_paper_text(m))
        li.append(f"Ledger: {_e(P.get('predictions') or 0)} signals logged; {_e(T.get('resolved') or 0)} paper trades "
                  f"finished, {_e(T.get('open') or 0)} open; top 10 lists finished {_e(Kr.get('resolved') or 0)} of "
                  f"{_e(Kr.get('logged') or 0)}" + (f", average {_pct(Kr.get('avg_excess'), 1, True)} against all stocks"
                                                     if _num(Kr.get("avg_excess")) is not None else "") + ".")
        if P.get("left_out_for_data_holes"):
            li.append(f"{P['left_out_for_data_holes']} finished signals left out for holes in the price data.")
    for g in m.get("gaps") or []:
        li.append(f"Price data hole: {g.get('missing_weekdays')} weekdays missing between {_day(g.get('after'))} and "
                  f"{_day(g.get('before'))}. Short-term readings near it are less reliable.")
    rc = m.get("results_calendar_to")
    if m.get("as_of") and (not rc or str(rc) < str(m.get("as_of"))):
        li.append("Company results dates are not in this market's data"
                  + (f" after {_day(rc)}" if rc else "") + ", so the results hold-back cannot work: check a stock's "
                  "results date yourself.")
    if m.get("note"):
        li.append(str(m["note"]))
    if m.get("source"):
        li.append(f"Data: {m['source']}")
    if li:
        parts.append("<h4>Test and data details</h4><ul>" + "".join(f"<li>{_e(x)}</li>" for x in li) + "</ul>")
    if not parts:
        return ""
    return f'<details class="more"><summary>Details for experienced users</summary>{"".join(parts)}</details>'


PAST_LABEL = "Past test, not live"
LIVE_LABEL = "Live record"


def _live(m: dict) -> str:
    """The live forward record of the daily top 10 lists, from the ledger only. Never mixed with past-test numbers."""
    L, bench = m.get("live") or {}, _bench(m)
    out = [f'<section class="live" aria-label="{_e(LIVE_LABEL)}"><h3>{_e(LIVE_LABEL)} (logged before the results were '
           'known, not a past test)</h3>']
    if not L.get("lists_logged"):
        out.append("<p>Nothing has been logged for this market yet. The live record starts with the first daily "
                   "run.</p><p class=\"early\">Too early to judge: no pick has closed yet.</p></section>")
        return "".join(out)
    hold, nl = L.get("hold_days") or 20, L.get("lists_logged")
    out.append(f"<p>Every daily run logs its top 10 list, to hold for {_e(hold)} trading days. Logging started "
               f"{_e(_day(L.get('since')))}: {_e(L.get('picks_logged'))} picks in {_e(nl)} list{'' if nl == 1 else 's'}, "
               f"<b>{_e(L.get('picks_closed') or 0)} closed</b> and <b>{_e(L.get('picks_open') or 0)} still open</b>.</p>")
    hit, avg = _num(L.get("hit_rate")), _num(L.get("avg_ret_net"))
    top, idx = _num(L.get("avg_top_ret_vs_index")), _num(L.get("avg_index_ret"))
    tiles = [_tile(f"{L.get('picks_closed') or 0} / {L.get('picks_open') or 0}", "picks closed / still open")]
    if L.get("picks_scored"):
        tiles.append(_tile(odds_text(hit).replace("about ", "").capitalize() if hit is not None else "n/a",
                           "closed picks that made money after costs", hit is not None and hit < 0.5))
        tiles.append(_tile(_pct(avg, 2, True) if avg is not None else "n/a",
                           "average result per closed pick, after costs", avg is not None and avg <= 0))
        if top is not None and idx is not None:
            nv = L.get("lists_vs_index")
            tiles.append(_tile(f"{_pct(top, 1, True)} vs {_pct(idx, 1, True)}",
                               f"top 10 list against {bench}, average per closed list ({nv} list"
                               f"{'' if nv == 1 else 's'}, {hold} trading days each)", top <= idx))
        else:
            tiles.append(_tile("n/a", f"top 10 list against {bench}: no index prices for the closed lists"))
    out.append('<div class="tiles">' + "".join(tiles) + "</div>")
    n = int(L.get("picks_scored") or 0)
    if n == 0:
        due = L.get("first_due")
        out.append('<p class="early">Too early to judge: no pick has closed yet'
                   + (f"; the first list closes around {_e(_day(due))}" if due else "") + ".</p>")
    elif L.get("too_early"):
        out.append(f'<p class="early">Too early to judge: only {n} picks have closed. About {L.get("min_closed") or 30} '
                   "are needed before these numbers mean much, and a few hundred to judge the tool.</p>")
    else:
        out.append(f"<p>{n} picks have closed. Daily lists overlap, so they are not independent; treat this as a "
                   "first look, not proof.</p>")
    if L.get("left_out_for_data_holes"):
        out.append(f"<p>{_e(L['left_out_for_data_holes'])} closed lists are left out of the averages because the "
                   "price data had a hole during their hold.</p>")
    return "".join(out) + "</section>"


PAPER_LABEL = "Pretend account (paper money, no real orders)"


def _paper_account(m: dict) -> str:
    """The pretend account against a plain index SIP and simply holding the index, from the same start day."""
    A = m.get("paper_account") or {}
    cur, loc = m.get("currency") or "", m.get("locale") or "en-US"
    out = [f'<section class="paper" aria-label="{_e(PAPER_LABEL)}"><h3>{_e(PAPER_LABEL)}</h3>']
    if not A.get("started"):
        if not A:           # never run for this market: nothing to show
            return ""
        out.append("<p>The pretend account has not started yet. It starts with the first daily top 10 list "
                   "logged with fresh prices.</p></section>")
        return "".join(out)
    T = A.get("tool") or {}
    watch = bool(A.get("watch_only"))
    out.append(f"<p>Started {_e(_day(T.get('start_date')))} with {_e(_money(T.get('start_cash'), cur, loc))} of pretend "
               f"money. Each day it puts equal amounts into the top {_e(A.get('slots'))} names it does not already hold, "
               f"at the next opening price, and sells at the stop, the target or after {_e(A.get('hold_days'))} trading "
               f"days, with {_e(_pct(A.get('cost_round_trip'), 1))} costs per round trip. Every order is logged before "
               "its result is known.</p>")
    if watch:
        out.append('<p class="stale">Watch only: this is a pretend account to see how the model would have done. It is '
                   "not a pick list and nothing here is traded.</p>")
    rows = [("Tool's paper account", T.get("start_date"), T.get("start_cash"), T.get("value"), T.get("return"))]
    S, I = A.get("sip"), A.get("index")
    if S:
        rows.append((f"Index SIP ({_money(S.get('monthly'), cur, loc)} a month, {S.get('months_bought')} bought so far)",
                     S.get("start_date"), S.get("start_cash"), S.get("value"), S.get("return")))
    if I:
        b = _bench(m)
        rows.append((f"{b[:1].upper() + b[1:]}, held from the start", I.get("start_date"), T.get("start_cash"),
                     I.get("value"), I.get("return")))
    body = "".join(f'<tr><td>{_e(a)}</td><td>{_e(_day(b))}</td><td class="n">{_e(_money(c, cur, loc))}</td>'
                   f'<td class="n">{_e(_money(d, cur, loc))}</td><td class="n">{_e(_pct(r, 2, True))}</td></tr>'
                   for a, b, c, d, r in rows)
    out.append('<div class="tw"><table><thead><tr><th>Account</th><th>Since</th><th class="n">Start money</th>'
               f'<th class="n">Value now</th><th class="n">Change</th></tr></thead><tbody>{body}</tbody></table></div>')
    n = int(T.get("closed") or 0)
    ex = T.get("exits") or {}
    out.append(f"<p>Trades: <b>{n} closed</b> ({_e(ex.get('target', 0))} at the target, {_e(ex.get('stop', 0))} at the "
               f"stop, {_e(ex.get('time', 0))} after the time limit), <b>{_e(T.get('open') or 0)} open</b>, "
               f"{_e(T.get('pending') or 0)} waiting for the next open. Cash: {_e(_money(T.get('cash'), cur, loc))}.</p>")
    if n:
        out.append(f"<p>Closed trades that made money after costs: {_e(_pct(T.get('win_rate')))}; average result "
                   f"{_e(_pct(T.get('avg_ret_net'), 2, True))}.</p>")
    if A.get("too_early", True):
        out.append(f'<p class="early">Too early to judge: {n} of the {_e(A.get("min_closed") or 30)} closed trades '
                   "needed before these numbers mean much (and a few hundred to judge the tool).</p>")
    else:
        out.append(f"<p>{_e(A.get('verdict'))}</p>")
    pos = T.get("positions") or []
    if pos:
        pr = "".join(f'<tr><td>{_e(p["symbol"])}</td><td>{_e(_day(p.get("fill_date")))}</td>'
                     f'<td class="n">{_e(_money(p.get("entry"), cur, loc))}</td>'
                     f'<td class="n">{_e(_money(p.get("stop"), cur, loc))}</td>'
                     f'<td class="n">{_e(_money(p.get("target"), cur, loc))}</td>'
                     f'<td class="n">{_e(_pct(p.get("ret_so_far"), 1, True))}</td></tr>' for p in pos)
        out.append('<details><summary>Open pretend positions</summary><div class="tw"><table><thead><tr><th>Name</th>'
                   '<th>Bought</th><th class="n">Price paid</th><th class="n">Stop</th><th class="n">Target</th>'
                   f'<th class="n">So far</th></tr></thead><tbody>{pr}</tbody></table></div></details>')
    pend = T.get("pending_orders") or []
    if pend:
        out.append("<p>Waiting for the next open: " + _e(", ".join(p["symbol"] for p in pend)) + ".</p>")
    return "".join(out) + "</section>"


WATCH_TAB = "Crypto (watch only)"


def _watch_panel(i: int, w: dict) -> str:
    """Crypto, WATCH-ONLY: the model's latest top 5 and its pretend account. Never shown as picks."""
    R = w.get("ranked") or {}
    rows = "".join(f'<tr><td class="n">{_e(r.get("rank"))}</td><td>{_e(r.get("symbol"))}</td>'
                   f'<td class="n">{_e(_money(r.get("close"), "$"))}</td></tr>' for r in (R.get("top") or []))
    lst = ('<div class="tw"><table><thead><tr><th class="n">Rank</th><th>Coin</th><th class="n">Close</th></tr></thead>'
           f"<tbody>{rows}</tbody></table></div>") if rows else '<p class="empty">No list yet.</p>'
    day = R.get("decision_date")
    return (f'<section class="panel" id="p{i}" aria-label="{_e(WATCH_TAB)}"><p class="dateline">'
            f'{_e(WATCH_TAB)}' + (f": prices from {_e(_day(day))} (UTC day)." if day else ".") + "</p>"
            '<p class="stale">Watch only. Crypto is very risky and this model did not beat simply holding the coins '
            "equally in its past test by more than luck could give. These are not picks.</p>"
            f"<h2>The model's top 5 today</h2>{lst}<p class=\"lead\">{_e(R.get('note') or '')}</p>"
            f"{_paper_account({**w, 'bench': ''})}</section>")


def _historical_panel(i: int, m: dict) -> str:
    """A market with past prices only (Brazil): marked historical, no picks, only the past test."""
    name = m.get("name") or m.get("key") or "Market"
    end = m.get("prices_end")
    line = (f"{name}: historical only. Prices end {_day(end)}." if end else f"{name}: historical only.")
    head = f'<p class="headline">{_e(m["headline"])}</p>' if m.get("headline") else ""
    return (f'<section class="panel" id="p{i}" aria-label="{_e(name)}"><p class="dateline">{_e(line)}</p>{head}'
            '<p class="stale">Historical only: this market\'s prices end years ago, so there are no live picks and no '
            "live record here. It is shown only as a past test on a market the model never saw while it was being "
            f"built.</p><h2>How it has done</h2>{_score(m)}{_more(m)}</section>")


def _panel(i: int, m: dict, built: str) -> str:
    if m.get("historical"):
        return _historical_panel(i, m)
    age = stale_days(m.get("as_of"), built)
    name = m.get("name") or m.get("key") or "Market"
    if m.get("as_of"):
        line = f"{name}: prices from the close of {_day(m['as_of'])}."
    else:
        line = f"{name}: no prices yet."
    stale = ""
    if age is not None and age > STALE_DAYS:
        stale = (f'<p class="stale">These prices are {age} days old (page made {_e(_day(built))}). Do not use these '
                 "levels today: the next open has passed. Update the data first.</p>")
    head = f'<p class="headline">{_e(m["headline"])}</p>' if m.get("headline") else ""
    return (f'<section class="panel" id="p{i}" aria-label="{_e(name)}"><p class="dateline">{_e(line)}</p>{head}'
            f'{_live(m)}{_paper_account(m)}{stale}<h2>Today\'s picks</h2>{_picks(m)}<h2>How it has done</h2>{_score(m)}'
            f'{_more(m)}</section>')


HOW_TO = ["Pick a market tab: India or US. Brazil is a past test only, with no live picks.",
          "Check the date line. If it says the prices are old, ignore the levels.",
          "Look only at Strong picks. Watch means wait; Skip means leave it.",
          ("Paper trade only: enter if the next open is inside the entry zone, then exit at the stop or the target, "
           "whichever comes first (or after 20 trading days)."),
          ("Each card has a risk plan: the stop and target are fixed before entry. Set your account size and "
           "maximum loss per trade once (config/risk.toml) to see how many shares keep a stop-out within your limit."),
          "Read the live record at the top first. Until about 30 picks have closed it is too early to judge.",
          "Past test numbers are marked \"Past test, not live\". Read them before you trust any of it."]


SIP_TAB = "Monthly investing (SIP)"
SIP_HOW_TO = ("New to investing? Start with the \"Monthly investing (SIP)\" tab: in this tool's past tests, plain "
              "monthly investing in the index did better than the picks.")


def _ratio(x) -> str:
    v = _num(x)
    return "n/a" if v is None else f"{v:.2f}×"


def _sip_market(m: dict) -> str:
    cur, loc = m.get("currency") or "", m.get("locale") or "en-US"
    money = lambda x: _money(x, cur, loc).rsplit(".", 1)[0]
    s = m.get("sim") or {}
    name = m.get("name") or m.get("key")
    out = [f"<h3>{_e(name)}: {_e(money(m.get('example')))} a month in {_e(m.get('index'))}</h3>"]
    if s.get("months"):
        out.append(
            f"<p>{_e(PAST_SIP)}: if you had put {_e(money(m.get('example')))} in on the first trading day of every "
            f"month from {_e(_day(s.get('start')))} to {_e(_day(s.get('end')))}, after a "
            f"{_e(_pct(s.get('cost'), 1))} cost on each buy:</p>"
            '<div class="tw"><table><tbody>'
            f'<tr><th>Months invested</th><td class="n">{s["months"]}</td></tr>'
            f'<tr><th>Total put in</th><td class="n">{_e(money(s.get("invested")))}</td></tr>'
            f'<tr><th>Value at the last price</th><td class="n">{_e(money(s.get("value")))}</td></tr>'
            f'<tr><th>Yearly rate earned (XIRR)</th><td class="n">{_e(_pct(s.get("xirr"), 1))}</td></tr>'
            f'<tr><th>Worst fall of the index from a peak</th><td class="n">{_e(_pct(s.get("index_max_drop"), 0))}</td></tr>'
            f'<tr><th>Lowest point against the money put in</th><td class="n">{_e(_pct(s.get("worst_vs_put_in"), 0, True))}</td></tr>'
            "</tbody></table></div>")
    rows = "".join(
        f'<tr><td>{r["years"]} years</td><td class="n">{r.get("n", 0)}</td>'
        f'<td class="n">{_e(_pct(r.get("worst"), 1))} ({_e(_ratio(r.get("worst_multiple")))})</td>'
        f'<td class="n">{_e(_pct(r.get("middle"), 1))} ({_e(_ratio(r.get("middle_multiple")))})</td>'
        f'<td class="n">{_e(_pct(r.get("best"), 1))} ({_e(_ratio(r.get("best_multiple")))})</td>'
        f'<td class="n">{_e(_pct(r.get("share_below"), 0))}</td></tr>'
        for r in (m.get("ranges") or []) if r.get("n"))
    if rows:
        out.append(
            f"<h4>{_e(PAST_SIP)}: every start month</h4><p class=\"lead\">The same plan started in every month from "
            f"{_e(_day(m.get('prices_from')))}, for each length that had fully ended by {_e(_day(m.get('prices_end')))}. "
            "Yearly rate earned, with the money multiple (value ÷ money put in) in brackets.</p>"
            '<div class="tw"><table><thead><tr><th>Length</th><th class="n">Start months</th><th class="n">Worst</th>'
            '<th class="n">Middle</th><th class="n">Best</th><th class="n">Ended below money put in</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>")
    if m.get("note"):
        out.append(f'<p class="lead">{_e(m["note"])}</p>')
    return "".join(out)


PAST_SIP = "In past years"
SIP_HOW = ["Pick an amount you can spare every month, even in a bad year, and keep it the same.",
           "On the same day each month it buys units of an index fund, whatever the price. When prices are low the "
           "same money buys more units; when they are high it buys fewer.",
           "Over many years this smooths out the ups and downs. It does not stop losses: in a fall the pot can sit "
           "below the money put in for months or years.",
           "The numbers here are what happened in past years on real prices. They are not a forecast."]


def _sip_panel(i: int, sp: dict) -> str:
    how = "".join(f"<li>{_e(x)}</li>" for x in SIP_HOW)
    mkts = "".join(_sip_market(m) for m in (sp.get("markets") or [])) or (
        '<p class="empty">No index prices on disk yet, so there is nothing to show.</p>')
    mix = "".join(f'<tr><td>{_e(r["horizon"])}</td><td class="n">{_e(r["safer"])}</td>'
                  f'<td class="n">{_e(r["index"])}</td><td>{_e(r["why"])}</td></tr>' for r in (sp.get("mix") or []))
    first = "".join(f"<li>{_e(x)}</li>" for x in (sp.get("first") or []))
    return (f'<section class="panel" id="p{i}" aria-label="{_e(SIP_TAB)}"><p class="dateline">{_e(SIP_TAB)}</p>'
            f'<p class="notice">{_e(sp.get("notice") or NOTICE)}</p>'
            f"<h2>How monthly investing works</h2><ol>{how}</ol>"
            f"<h2>{_e(PAST_SIP)}: monthly investing in the index</h2>{mkts}"
            "<h2>A plain long-term mix</h2><p class=\"lead\">General education, not advice. A common rule of thumb "
            "from beginner guides: the sooner you need the money, the more of it stays in safer savings.</p>"
            '<div class="tw"><table><thead><tr><th>When you need the money</th><th class="n">Safer savings</th>'
            f'<th class="n">Broad index fund</th><th>Why</th></tr></thead><tbody>{mix}</tbody></table></div>'
            f"<h3>Before any of this</h3><ul>{first}</ul>"
            f'<p class="verdict">{_e(sp.get("honest") or "")}</p></section>')


def render(data: dict) -> str:
    if "markets" not in data:  # a single-market payload (older callers)
        data = page([data])
    mk = list(data.get("markets") or [])
    sip = data.get("sip")
    if data.get("watch"):
        mk.append({"name": WATCH_TAB, "watch": data["watch"]})
    if sip:
        mk.append({"name": SIP_TAB, "sip": sip})
    built = str(data.get("built") or "")
    radios = "".join(f'<input type="radio" class="tabin" name="mk" id="mk{i}" aria-label="{_e(m.get("name") or m.get("key"))}"'
                     f'{" checked" if i == 0 else ""}>' for i, m in enumerate(mk))
    tabs = ("" if len(mk) < 2 else '<nav class="tabs" aria-label="Market">' + "".join(
        f'<label for="mk{i}">{_e(m.get("name") or m.get("key"))}</label>' for i, m in enumerate(mk)) + "</nav>")
    css_tabs = "".join(f"#mk{i}:checked~main #p{i}{{display:block}}"
                       f"#mk{i}:checked~header label[for=mk{i}]{{background:var(--ink);color:var(--bg)}}"
                       f"#mk{i}:focus-visible~header label[for=mk{i}]{{outline:3px solid var(--acc);outline-offset:2px}}"
                       for i in range(len(mk)))
    panels = "".join(_sip_panel(i, m["sip"]) if m.get("sip") else _watch_panel(i, m["watch"]) if m.get("watch")
                     else _panel(i, m, built) for i, m in enumerate(mk)) or (
        '<section class="panel" id="p0" style="display:block"><h2>Today\'s picks</h2><p class="empty"><b>No picks '
        'today.</b> No market has been run yet.</p></section>')
    how = "".join(f"<li>{_e(x)}</li>" for x in ([HOW_TO[0], SIP_HOW_TO] + HOW_TO[1:] if sip else HOW_TO))
    gloss = "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in (
        ("Strong / Watch / Skip", "The engine's HIGH / LOW / NO TRADE levels in plain words."),
        ("Odds", ("Out of 100 similar past setups, about how many reached the target before the stop within 20 "
                  "trading days.")),
        ("Entry zone", ("The paper trade starts at the next session's opening price, only if that price is inside "
                        "the zone.")),
        ("Stop and target", ("Exit levels set from the stock's recent daily range (1 ATR below and 2 ATR above). A "
                             "win is about twice a loss, so about 1 in 3 is roughly break-even after costs.")),
        ("Risk plan", ("The exits fixed before entry, the most shares that keep a stop-out within your own "
                       "maximum loss (costs included, rounded down) and simulated odds of target first, stop first or "
                       "neither within 20 trading days, with how well those odds matched real results in past tests.")),
        ("R", "A result measured in stop distances: +2R is a full win, −1R a full loss, after costs."),
        ("Top 10 list", ("A slower idea: hold the 10 best-ranked stocks in equal amounts for 20 trading days, then "
                         "rank again. No stop or target.")),
        ("Tested on past prices", ("Every past result was made only with data available before that day. The "
                                   "latest 12 months are kept back for one final check."))))
    return (PAGE.replace("__CSS_TABS__", css_tabs).replace("__RADIOS__", radios).replace("__TABS__", tabs)
            .replace("__HOW__", how).replace("__PANELS__", panels).replace("__GLOSS__", gloss)
            .replace("__BUILT__", _e(_day(built) if built else "")).replace("__NOTICE__", _e(NOTICE))
            .replace("__DISCLAIMER__", _e(DISCLAIMER)))


def write(data: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(data), encoding="utf-8")
    return path


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Daily stock picks (paper trading)</title>
<style>
:root{--bg:#fff;--ink:#111;--mut:#555;--soft:#f2f2f2;--line:#d6d6d6;--acc:#0a58ca;--good:#0b7a35;--bad:#c4122f;--warn:#fff4d6;--warnb:#c98a00}
@media(prefers-color-scheme:dark){:root{--bg:#111;--ink:#f1f1f1;--mut:#b0b0b0;--soft:#1e1e1e;--line:#3a3a3a;--acc:#6ea8fe;--good:#4cc27a;--bad:#ff6b7d;--warn:#2b2410;--warnb:#e0a82e}}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;overflow-x:hidden}
header,main,footer{max-width:960px;margin:0 auto;padding:16px max(16px,env(safe-area-inset-left,0px))}
h1{font-size:26px;line-height:1.2;margin:4px 0 8px}
h2{font-size:22px;margin:28px 0 8px;padding-top:10px;border-top:3px solid var(--ink)}
h3{font-size:17px;margin:18px 0 8px}h4{font-size:16px;margin:16px 0 6px}
p{margin:.45em 0}
.notice{background:var(--soft);border-left:5px solid var(--bad);padding:8px 12px;font-weight:600}
.how{border:2px solid var(--line);padding:6px 14px;margin:12px 0}
.how h2{border:0;margin:6px 0;padding:0;font-size:18px}
.how ol{margin:4px 0 8px;padding-left:22px}.how li{margin:3px 0}
.tabin{position:absolute;opacity:0;width:1px;height:1px;pointer-events:none}
.tabs{display:flex;gap:10px;margin:14px 0 2px}
.tabs label{flex:1;text-align:center;font-weight:700;font-size:17px;min-height:48px;display:flex;align-items:center;justify-content:center;padding:6px 12px;border:2px solid var(--ink);border-radius:10px;cursor:pointer;background:var(--bg);color:var(--ink)}
.panel{display:none}
__CSS_TABS__
.dateline{font-size:18px;font-weight:700;margin-top:6px}
.stale{background:var(--warn);border-left:5px solid var(--warnb);padding:8px 12px;font-weight:600}
.count{font-size:17px}.lead{color:var(--mut)}
.picks{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:14px;margin-top:10px}
.pick{border:1px solid var(--line);border-top:5px solid var(--line);border-radius:10px;padding:10px 12px}
.pick.Strong{border-top-color:var(--good)}.pick.Watch{border-top-color:var(--warnb)}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.sym{font-weight:800;font-size:20px;overflow-wrap:anywhere}.rk{color:var(--mut);font-weight:600}
.badge{font-weight:800;font-size:14px;padding:3px 10px;border-radius:999px;border:2px solid var(--line);color:var(--mut)}
.badge.Strong{background:var(--good);border-color:var(--good);color:#fff}
.badge.Watch{border-color:var(--warnb);color:var(--ink)}
.mean{font-size:14px;color:var(--mut)}
.odds{font-size:16px}
.lv{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;margin:8px 0}
.lv div{background:var(--soft);padding:6px 8px;border-radius:6px}
.lv span{display:block;font-size:12px;color:var(--mut);line-height:1.25}
.lv b{font-size:15px;overflow-wrap:anywhere}
@media(max-width:420px){.lv{grid-template-columns:minmax(0,1fr)}.lv div{display:flex;justify-content:space-between;gap:8px;align-items:baseline}}
.plan{border-top:1px dashed var(--line);margin-top:8px;padding-top:4px;font-size:14px}
.plan h4{margin:4px 0;font-size:15px}.plan .set{font-weight:600}.plan .size{font-size:15px}.plan .rel{color:var(--mut)}
.why{font-size:15px}.flag{color:var(--bad);font-weight:600;font-size:14px}
details{margin-top:6px}summary{cursor:pointer;color:var(--acc);font-weight:600;min-height:32px;padding:4px 0}
details ul{padding-left:20px;font-size:14px;margin:4px 0}
.empty{background:var(--soft);padding:14px;border-radius:8px}
.verdict{font-size:18px;font-weight:700;border-left:5px solid var(--good);padding:8px 12px;background:var(--soft)}
.verdict.no{border-left-color:var(--bad)}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,200px),1fr));gap:10px}
.tile{background:var(--soft);padding:10px 12px;border-radius:8px}
.tile b{display:block;font-size:24px;line-height:1.15}.tile span{font-size:14px;color:var(--mut)}
.tile.bad b{color:var(--bad)}
.headline{font-size:17px;font-weight:600;border-left:5px solid var(--bad);padding:6px 12px;background:var(--soft)}
.live{border:2px solid var(--ink);border-radius:10px;padding:4px 12px 10px;margin:12px 0}
.live h3{margin-top:8px}.early{font-weight:700;color:var(--bad)}
h3.past{border-top:1px dashed var(--line);padding-top:10px}
.more{border-top:1px solid var(--line);margin-top:22px;padding-top:6px}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px;border-bottom:1px solid var(--line)}th{color:var(--mut);font-weight:600}
.n{text-align:right;font-variant-numeric:tabular-nums}
dl{margin:6px 0}dt{font-weight:700;margin-top:8px}dd{margin:0}
footer{color:var(--mut);font-size:14px;border-top:3px solid var(--ink);margin-top:24px}
label:focus-visible,summary:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
</style></head><body>
__RADIOS__
<header>
<h1>Daily stock picks</h1>
<p class="notice">__NOTICE__</p>
<section class="how"><h2>How to use this</h2><ol>__HOW__</ol></section>
__TABS__
</header>
<main>
__PANELS__
<details class="more"><summary>What the words mean</summary><dl>__GLOSS__</dl></details>
</main>
<footer><p><strong>__NOTICE__</strong> __DISCLAIMER__ Not registered with SEBI or the SEC as research or advice. Many
picks lose. Page made __BUILT__.</p></footer>
</body></html>
"""
