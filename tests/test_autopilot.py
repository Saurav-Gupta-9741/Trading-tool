"""Autopilot (ce.autopilot): the challenger switch rule, switching back, the idea counter and its stricter bar, the
once-a-week gate, the failure counter, and that a run against a copy leaves the real live folder untouched.
Pretend money only."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ce.autopilot import challenger as C
from ce.autopilot import models as M
from ce.autopilot import run as R
from ce.autopilot import state as S
from ce.ledger.ledger import Ledger
from ce.paper import account as A

REAL_LIVE = Path("/mnt/project-files/confidence-engine-live")
MK = "nse_mirror"
CH = "test_idea_v1"


def _closes(lg, acct, n, ret, start="2027-01-04"):
    lg.append("paper_start", {"account": acct, "start_date": start, "start_cash": 100000})
    days = pd.bdate_range(start, periods=n + 25)
    for i in range(n):
        lg.append("paper_close", {"account": acct, "order": f"{acct}{i}", "symbol": f"S{i}",
                                  "fill_date": str(days[i].date()), "exit_date": str(days[i + 20].date()),
                                  "ret_net": ret, "pnl": ret * 1000, "proceeds": 1000 * (1 + ret), "reason": "time"})


def _index(ret_per_day=0.0):
    d = pd.bdate_range("2026-12-01", periods=200)
    return pd.DataFrame({"date": d, "close": 100 * (1 + ret_per_day) ** np.arange(len(d))})


def _state():
    return S.default_state("2026-12-24")


def _with_challenger(st):
    st["models"][MK]["challenger"] = CH
    return st


def test_switch_needs_30_closed_trades_beating_current_and_index(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    _closes(lg, "tool", 30, 0.001)
    _closes(lg, M.account_name(CH, MK), 29, 0.02)
    st = _with_challenger(_state())
    r = C.maybe_switch(lg, st, MK, _index(), "2027-03-01")
    assert not r["ok"] and "29" in r["why"] and st["models"][MK]["current"] == M.baseline_model(MK)
    assert not [e for e in lg.events("model_change")]
    # the 30th trade: now it beats both the current model and a flat index
    lg.append("paper_close", {"account": M.account_name(CH, MK), "order": "x", "symbol": "X", "fill_date": "2027-02-01",
                              "exit_date": "2027-03-01", "ret_net": 0.02})
    r = C.maybe_switch(lg, st, MK, _index(), "2027-03-02")
    assert r["ok"] and r["switched"]
    assert st["models"][MK] == {"current": CH, "challenger": None, "previous": [M.baseline_model(MK)]}
    ev = [e["payload"] for e in lg.events("model_change")]
    assert ev[-1]["event"] == "model_switch" and ev[-1]["to"] == CH and ev[-1]["evidence"]["challenger_closed"] == 30
    assert lg.verify().ok


def test_no_switch_when_index_or_current_is_better(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    _closes(lg, "tool", 10, 0.03)                                # current better
    _closes(lg, M.account_name(CH, MK), 30, 0.02)
    r = C.compare(lg, MK, M.baseline_model(MK), CH, _index())
    assert not r["ok"] and not r["beats_current"] and r["beats_index"]
    lg2 = Ledger(tmp_path / "l2.jsonl")
    _closes(lg2, "tool", 10, 0.0)
    _closes(lg2, M.account_name(CH, MK), 30, 0.02)
    r = C.compare(lg2, MK, M.baseline_model(MK), CH, _index(0.002))   # index ~ +4% per 20 sessions
    assert not r["ok"] and r["beats_current"] and not r["beats_index"]
    # current trades from before the challenger started do not count for the comparison
    lg3 = Ledger(tmp_path / "l3.jsonl")
    _closes(lg3, "tool", 10, 0.0, start="2026-01-05")
    _closes(lg3, M.account_name(CH, MK), 30, 0.02)
    assert "no closed trades of the current model" in C.compare(lg3, MK, M.baseline_model(MK), CH, _index())["why"]


def test_switch_back_restores_previous_and_is_logged(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    st = _state()
    with pytest.raises(ValueError):
        C.switch_back(lg, st, MK, "nothing to go back to", "2027-03-03")
    st["models"][MK].update({"current": CH, "previous": [M.baseline_model(MK)]})
    ev = C.switch_back(lg, st, MK, "worse than expected", "2027-03-03")
    assert ev["event"] == "model_switch_back" and ev["to"] == M.baseline_model(MK) and ev["from"] == CH
    assert st["models"][MK] == {"current": M.baseline_model(MK), "challenger": None, "previous": []}
    assert next(lg.events("model_change"))["payload"]["event"] == "model_switch_back" and lg.verify().ok


def test_idea_counter_raises_the_bar(tmp_path):
    rng = np.random.default_rng(0)
    r = rng.normal(0.006, 0.02, 136)                     # a decent 20-day block record (Sharpe ~0.3 per block)
    few, many = M.pass_bar(r, 2), M.pass_bar(r, 5000)
    assert few["luck_bar_sharpe_per_block"] < many["luck_bar_sharpe_per_block"]
    assert few["deflated_sharpe"] > many["deflated_sharpe"]
    assert few["ok"] and not many["ok"]
    st = _state()
    assert st["ideas_tried"] == S.IDEAS_TRIED_2026_12_24 == 57
    with pytest.raises(FileNotFoundError):
        S.record_idea(st, tmp_path / "missing_plan.md")
    plan = tmp_path / "x_plan.md"
    plan.write_text("plan")
    S.record_idea(st, plan, variants=2, today="2027-01-01")
    assert st["ideas_tried"] == 59 and st["ideas_log"][-1]["ideas_tried_after"] == 59
    with pytest.raises(ValueError):
        S.record_idea(st, plan, variants=0)


def _dummy_rank(data, s, as_of):
    p = data["prices"]
    last = p[p["date"] == as_of].sort_values("symbol")
    return {"top": [{"rank": i + 1, "symbol": r.symbol, "close": float(r.close)} for i, r in enumerate(last.itertuples())]}


def _candidate(block_returns, **ev):
    evidence = {"plan": "reports/x_plan.md", "plan_written_before_run": True, "passed_pre_declared_rule": True,
                "unseen_data": True, "uses_locked_year": False, "block_returns": list(block_returns), **ev}
    return M.Candidate(CH, (MK,), _dummy_rank, evidence)


def test_only_a_passed_idea_may_become_challenger(tmp_path, monkeypatch):
    lg = Ledger(tmp_path / "l.jsonl")
    st = _state()
    monkeypatch.setattr(M, "CANDIDATES", {})
    with pytest.raises(KeyError):
        C.set_challenger(lg, st, MK, CH, "2027-01-01")               # not in the registry
    strong = np.random.default_rng(1).normal(0.02, 0.02, 136)
    M.register(_candidate(strong, passed_pre_declared_rule=False))
    with pytest.raises(ValueError, match="pre-declared rule"):
        C.set_challenger(lg, st, MK, CH, "2027-01-01")
    M.register(_candidate(strong, uses_locked_year=True))
    with pytest.raises(ValueError, match="locked year"):
        C.set_challenger(lg, st, MK, CH, "2027-01-01")
    M.register(_candidate(np.random.default_rng(2).normal(0.002, 0.02, 136)))   # weak: fails the deflated bar
    with pytest.raises(ValueError, match="deflated Sharpe"):
        C.set_challenger(lg, st, MK, CH, "2027-01-01")
    assert not list(lg.events("model_change"))
    M.register(_candidate(strong))
    ev = C.set_challenger(lg, st, MK, CH, "2027-01-01")
    assert ev["event"] == "challenger_added" and st["models"][MK]["challenger"] == CH and ev["bar"]["ok"]
    with pytest.raises(ValueError, match="already has a challenger"):
        C.set_challenger(lg, st, MK, CH, "2027-01-02")


def test_challenger_runs_its_own_pretend_account_in_the_same_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "CANDIDATES", {})
    M.register(_candidate([]))
    days = pd.bdate_range("2027-01-04", periods=40)
    rows = [{"symbol": sy, "date": d, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0}
            for sy in ("AAA", "BBB") for d in days]
    data = {"prices": pd.DataFrame(rows)}
    d0, d1 = days[20], days[21]
    lg = Ledger(tmp_path / "ledger_nse_mirror.jsonl")
    lg.append("ranking", {"decision_date": str(d0.date()), "top": [{"rank": 1, "symbol": "AAA", "close": 100.0}]})
    monkeypatch.setattr(A, "_now", lambda: f"{d0.date()}T12:00:00+00:00")
    upto = {"prices": data["prices"][data["prices"]["date"] <= d0]}
    r = C.model_step(CH, MK, None, upto, d0, lg, "challenger", fresh=True, today=str(d0.date()))
    assert r["list_logged"] and r["today"]["orders"] == 2
    again = C.model_step(CH, MK, None, upto, d0, lg, "challenger", fresh=True, today=str(d0.date()))
    assert not again["list_logged"] and again["today"]["orders"] == 0            # once a day
    orders = [e["payload"] for e in lg.events("paper_order")]
    assert {o["account"] for o in orders} == {f"model:{CH}"} and {o["model_id"] for o in orders} == {CH}
    mr = next(lg.events("model_ranking"))["payload"]
    assert mr["model_id"] == CH and mr["role"] == "challenger" and mr["result_known"] is False
    # the original model's ranking is untouched and still the one its own account reads
    from ce.paper.run import ranking_for
    assert [t["symbol"] for t in ranking_for(lg, str(d0.date()))["top"]] == ["AAA"]
    # stale prices: no new list, but pending orders still fill
    upto1 = {"prices": data["prices"][data["prices"]["date"] <= d1]}
    monkeypatch.setattr(A, "_now", lambda: f"{d1.date()}T12:00:00+00:00")
    st = C.model_step(CH, MK, None, upto1, d1, lg, "challenger", fresh=False, today="2027-03-01")
    assert not st["list_logged"] and st["today"]["fills"] == 2 and st["today"]["orders"] == 0
    assert lg.verify().ok


def test_weekly_gate_once_a_week(tmp_path, monkeypatch):
    live = tmp_path / "live"
    S.save(live, S.default_state("2026-12-24"))
    st = S.load(live)
    assert not S.improvement_due(st, "2026-12-30") and S.improvement_due(st, "2026-12-31")
    assert R.weekly_part(live, today="2026-12-30")["ran"] is False
    assert S.load(live)["last_improvement"] == "2026-12-24"
    r = R.weekly_part(live, today="2026-12-31")
    assert r["ran"] and (live / "autopilot" / "weekly_2026-12-31.json").exists()
    assert S.load(live)["last_improvement"] == "2026-12-31"
    assert R.weekly_part(live, today="2027-01-01")["ran"] is False             # not again until 7 Jan
    assert R.weekly_part(live, today="2027-01-07")["ran"] is True


def _tree_digest(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _fake_daily(fail=False):
    def daily(s, markets, update=True, crypto_watch=True):
        lg = Ledger(s.for_market("nse_mirror").ledger_path)
        lg.append("note", {"text": "dry run"})
        r = {"error": "boom"} if fail else {"cards": 0}
        return {"markets": {"nse_mirror": r}, "ledgers_ok": {"ledger_nse_mirror.jsonl": lg.verify().ok},
                "ok": not fail, "page": str(s.reports_dir / "today.html")}
    return daily


def test_run_against_a_copy_leaves_the_real_live_folder_untouched(tmp_path, monkeypatch):
    from ce.jobs import nightly

    real = tmp_path / "real_live"
    lg = Ledger(real / "ledger" / "ledger_nse_mirror.jsonl")
    lg.append("note", {"text": "real line"})
    (real / "models" / "nse_mirror").mkdir(parents=True)
    (real / "models" / "nse_mirror" / "current.txt").write_text("model_x.pkl")
    S.save(real, S.default_state("2026-12-24"))
    before = _tree_digest(real)
    mnt_before = _tree_digest(REAL_LIVE / "ledger") if (REAL_LIVE / "ledger").exists() else None
    copy = tmp_path / "copy"
    shutil.copytree(real, copy)
    monkeypatch.setattr(nightly, "daily", _fake_daily())
    out = R.daily_part(copy, today="2026-12-28")
    assert out["ok"]
    sl = R.live_settings(copy)
    assert sl.for_market("nse_mirror").ledger_path == (copy / "ledger" / "ledger_nse_mirror.jsonl").resolve()
    assert sl.for_market("nse_mirror").model_dir == (copy / "models" / "nse_mirror").resolve()
    assert _tree_digest(real) == before                                     # the original: not one byte changed
    assert len((copy / "ledger" / "ledger_nse_mirror.jsonl").read_text().splitlines()) == 2
    assert S.load(copy)["last_daily"] == "2026-12-28"
    if mnt_before is not None:
        assert _tree_digest(REAL_LIVE / "ledger") == mnt_before


def test_failure_counter_skips_and_logs(tmp_path, monkeypatch):
    from ce.jobs import nightly

    live = tmp_path / "live"
    S.save(live, S.default_state("2026-12-24"))
    monkeypatch.setattr(nightly, "daily", _fake_daily(fail=True))
    for i in (1, 2):
        out = R.daily_part(live, today=f"2026-12-2{4 + i}")
        assert not out["ok"] and out["failures_in_a_row"] == i
    st = S.load(live)
    assert st["failures"] == 2 and st["failures_total"] == 2 and st["last_failure"]["where"] == "nse_mirror"
    monkeypatch.setattr(nightly, "daily", _fake_daily())
    assert R.daily_part(live, today="2026-12-27")["ok"]
    st = S.load(live)
    assert st["failures"] == 0 and st["failures_total"] == 2
    # 3 failures in a row: the weekly part checks no switch
    st.update({"failures": 3, "last_improvement": "2026-12-01"})
    st["models"][MK]["challenger"] = CH
    S.save(live, st)
    r = R.weekly_part(live, today="2026-12-27")
    assert r["ran"] and not r["healthy"] and "not checked" in r["switch_checks"][MK]["why"]


def test_state_file_on_the_live_folder_is_well_formed():
    p = REAL_LIVE / S.STATE_FILE
    if not p.exists():
        pytest.skip("no live folder here")
    st = json.loads(p.read_text())
    assert st["ideas_tried"] >= S.IDEAS_TRIED_2026_12_24 and st["failures"] >= 0
    assert all(m["challenger"] is None or isinstance(m["challenger"], str) for m in st["models"].values())
