"""A challenger model beside the current one, each with its own pretend account in the market's ledger.

* Daily: a model other than the market's original one logs its list as a ``model_ranking`` line (tagged with its
  model id, once per day, only on fresh prices) and trades it in its own pretend account ``model:<id>``. The original
  model keeps its ``tool`` account, logged by the nightly job.
* Switch rule (checked in the weekly part): the challenger becomes the current model only when it has at least 30
  closed live pretend trades AND, after costs, its average trade result beats both
  (a) the current model's average closed trade over the same period (trades filled on or after the challenger's
      start), and
  (b) the market index over the same holding windows (index close on each trade's fill day to its exit day, before
      any index cost, which makes the index harder to beat).
  The switch is a ``model_change`` line (event ``model_switch``) with the numbers, and the state file keeps the old
  model in ``previous`` so ``ce autopilot switch-back`` can restore it (event ``model_switch_back``).
Pretend money only: no broker, no exchange order system, no network.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ce.autopilot import models as M
from ce.ledger.ledger import Ledger
from ce.paper import account as A

MIN_CLOSED = 30
RULE = ("challenger becomes current only after >= 30 closed live pretend trades whose average result after costs "
        "beats both the current model's average closed trade over the same period and the index over the same "
        "holding windows")


def _account_events(ledger: Ledger, kind: str, acct: str) -> list[dict]:
    return [e["payload"] for e in ledger.events(kind) if e["payload"].get("account") == acct]


def model_ranking_for(ledger: Ledger, model_id: str, day: str) -> dict | None:
    rk = [e["payload"] for e in ledger.events("model_ranking")
          if e["payload"].get("model_id") == model_id and e["payload"].get("decision_date") == day]
    return rk[-1] if rk else None


def model_step(model_id: str, market: str, s, data: dict, as_of: pd.Timestamp, ledger: Ledger, role: str,
               fresh: bool = True, today: str | None = None) -> dict:
    """One day for a model other than the market's original: log its list (once, fresh prices only) and run its
    pretend account (fills and exits always; new orders only from a list logged for this day)."""
    from ce.paper.run import atr_on, paper_settings

    cand = M.CANDIDATES.get(model_id)
    if cand is None:
        raise KeyError(f"model {model_id} is not in the registry (ce.autopilot.models.CANDIDATES)")
    ds = str(pd.Timestamp(as_of).date())
    done = [str(e["payload"].get("decision_date")) for e in ledger.events("model_ranking")
            if e["payload"].get("model_id") == model_id]
    ranked = model_ranking_for(ledger, model_id, ds)
    logged = False
    if ranked is None and fresh and not (done and ds < max(done)):
        r = cand.rank(data, s, pd.Timestamp(as_of))
        if r:
            ranked = {**r, "decision_date": ds, "model_id": model_id, "role": role, "market": market,
                      "logged_on": today or str(date.today()), "result_known": False}
            ledger.append("model_ranking", ranked)
            logged = True
    cash, ml = paper_settings(market)
    cfg = A.config_for(market, cash, ml)
    sig = A.signals_from_ranked(ranked, [], atr_on(data["prices"], as_of), cfg) if ranked else []
    res = A.run_day(ledger, data["prices"], sig, as_of, cfg, market, None,
                    account=M.account_name(model_id, market), model_id=model_id)
    return {"model_id": model_id, "role": role, "list_logged": logged, "fresh": fresh,
            "today": res.get("today"), "closed": (res.get("tool") or {}).get("closed", 0)}


def _index_ret(px: pd.Series, a, b) -> float | None:
    s0, s1 = px[px.index <= pd.Timestamp(a)], px[px.index <= pd.Timestamp(b)]
    if s0.empty or s1.empty:
        return None
    return float(s1.iloc[-1] / s0.iloc[-1] - 1)


def compare(ledger: Ledger, market: str, current: str, challenger: str, index: pd.DataFrame | None) -> dict:
    """The switch rule's numbers (see the module notes). ``ok`` True only when every part holds."""
    ch_acct, cur_acct = M.account_name(challenger, market), M.account_name(current, market)
    start = _account_events(ledger, "paper_start", ch_acct)
    ch = _account_events(ledger, "paper_close", ch_acct)
    out = {"market": market, "current": current, "challenger": challenger, "rule": RULE, "min_closed": MIN_CLOSED,
           "challenger_closed": len(ch), "ok": False}
    if not start:
        out["why"] = "challenger has no pretend account yet"
        return out
    since = start[0]["start_date"]
    cur = [c for c in _account_events(ledger, "paper_close", cur_acct) if str(c["fill_date"]) >= since]
    out.update({"since": since, "current_closed": len(cur)})
    if len(ch) < MIN_CLOSED:
        out["why"] = f"only {len(ch)} closed challenger trades (need {MIN_CLOSED})"
        return out
    if not cur:
        out["why"] = "no closed trades of the current model over the same period to compare with"
        return out
    if index is None or not len(index):
        out["why"] = "no index prices to compare with"
        return out
    ix = index.assign(date=pd.to_datetime(index["date"])).sort_values("date")
    px = pd.Series(ix["close"].to_numpy(float), index=ix["date"]).groupby(level=0).last()
    pairs = [(float(c["ret_net"]), _index_ret(px, c["fill_date"], c["exit_date"])) for c in ch]
    pairs = [(a, b) for a, b in pairs if b is not None]       # the index side and the challenger side: same trades
    if len(pairs) < MIN_CLOSED:
        out["why"] = "index prices missing for too many of the challenger's trade windows"
        return out
    ch_m, cur_m = float(np.mean([c["ret_net"] for c in ch])), float(np.mean([c["ret_net"] for c in cur]))
    ch_ix, ix_m = float(np.mean([a for a, _ in pairs])), float(np.mean([b for _, b in pairs]))
    out.update({"challenger_avg_ret_net": ch_m, "current_avg_ret_net": cur_m, "index_avg_ret_same_windows": ix_m,
                "challenger_avg_ret_net_on_index_windows": ch_ix, "trades_vs_index": len(pairs),
                "beats_current": ch_m > cur_m, "beats_index": ch_ix > ix_m})
    out["ok"] = bool(ch_m > cur_m and ch_ix > ix_m)
    if not out["ok"]:
        out["why"] = "does not beat " + " and ".join(
            w for w, b in (("the current model", ch_m > cur_m), ("the index", ch_ix > ix_m)) if not b)
    return out


def maybe_switch(ledger: Ledger, st: dict, market: str, index: pd.DataFrame | None, today: str) -> dict:
    m = st["models"][market]
    if not m.get("challenger"):
        return {"market": market, "ok": False, "why": "no challenger"}
    cmp = compare(ledger, market, m["current"], m["challenger"], index)
    if cmp["ok"]:
        ledger.append("model_change", {"event": "model_switch", "market": market, "from": m["current"],
                                       "to": m["challenger"], "as_of": today, "rule": RULE, "evidence": cmp,
                                       "note": "Pretend money only."})
        m.setdefault("previous", []).append(m["current"])
        m["current"], m["challenger"] = m["challenger"], None
        cmp["switched"] = True
    return cmp


def switch_back(ledger: Ledger, st: dict, market: str, reason: str, today: str) -> dict:
    """Restore the model the last switch replaced (logged as ``model_switch_back``). The challenger slot is cleared."""
    m = st["models"][market]
    if not m.get("previous"):
        raise ValueError(f"{market}: no earlier model to switch back to")
    to = m["previous"].pop()
    ev = {"event": "model_switch_back", "market": market, "from": m["current"], "to": to, "as_of": today,
          "reason": reason or "by hand", "note": "Pretend money only."}
    ledger.append("model_change", ev)
    m["current"], m["challenger"] = to, None
    return ev


def set_challenger(ledger: Ledger, st: dict, market: str, model_id: str, today: str) -> dict:
    """Start ``model_id`` as the market's challenger, only if the registry has it and it is eligible at the running
    idea count (ce.autopilot.models.eligible)."""
    m = st["models"][market]
    if m.get("challenger"):
        raise ValueError(f"{market} already has a challenger ({m['challenger']})")
    if model_id == m["current"]:
        raise ValueError(f"{model_id} is already the current model")
    cand = M.CANDIDATES.get(model_id)
    if cand is None:
        raise KeyError(f"{model_id} is not in the registry: only an idea that passed its pre-declared test is listed")
    ok, why = M.eligible(cand, int(st.get("ideas_tried", 0)), market)
    if not ok:
        raise ValueError(f"{model_id} may not be a challenger: " + "; ".join(why))
    ev = {"event": "challenger_added", "market": market, "model_id": model_id, "current": m["current"],
          "as_of": today, "ideas_tried": int(st.get("ideas_tried", 0)), "evidence_plan": cand.evidence.get("plan"),
          "bar": M.pass_bar(cand.evidence.get("block_returns") or [], int(st.get("ideas_tried", 0)),
                            cand.evidence.get("trial_sharpe_var")),
          "note": "Pretend money only."}
    ledger.append("model_change", ev)
    m["challenger"] = model_id
    return ev
