"""The daily paper-trading run per market: separate ledgers and models per market, the ranked top-10 logged to the
ledger and scored once its holding window ends, the paper scoreboard, and the multi-market phone page."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.app import simple_page
from ce.config import SETTINGS
from ce.learning import loop
from ce.ledger.ledger import Ledger


def test_for_market_paths_are_separate(tmp_path):
    s = replace(SETTINGS, data_dir=tmp_path / "data", reports_dir=tmp_path / "rep",
                ledger_path=tmp_path / "data" / "ledger" / "ledger.jsonl")
    a, b = s.for_market("nse_mirror"), s.for_market("world_us")
    assert a.ledger_path.name == "ledger_nse_mirror.jsonl" and b.ledger_path.name == "ledger_world_us.jsonl"
    assert a.model_dir != b.model_dir and a.cards_dir != b.cards_dir
    # switching markets again never stacks suffixes; "real" keeps the original layout
    assert a.for_market("world_us").ledger_path == b.ledger_path
    assert b.for_market("real").ledger_path == s.ledger_path and b.for_market("real").model_dir == s.model_dir
    assert a.for_market("nse_mirror") is a


def _prices(n=40):
    d = pd.bdate_range("2024-01-01", periods=n)
    rows = []
    for sym, drift in (("UP", 1.0), ("FLAT", 0.0), ("DOWN", -1.0)):
        px = 100 + drift * np.arange(n)
        rows.append(pd.DataFrame({"symbol": sym, "date": d, "open": px, "high": px + 1, "low": px - 1, "close": px}))
    return pd.concat(rows, ignore_index=True)


def test_ranking_resolves_only_after_its_window(tmp_path):
    s = replace(SETTINGS, rank_every=5, cost_round_trip=0.0)
    lg = Ledger(tmp_path / "l.jsonl")
    p = _prices()
    d0 = p["date"].unique()[10]
    lg.append("ranking", {"decision_date": str(pd.Timestamp(d0).date()), "hold_days": 5, "cost_round_trip": 0.0,
                          "top": [{"rank": 1, "symbol": "UP"}], "universe": ["UP", "FLAT", "DOWN"]})
    # window not over: open of session t+1+5 not in the data yet
    assert loop.resolve_rankings(lg, p[p["date"] <= p["date"].unique()[15]], s) == 0
    assert loop.resolve_rankings(lg, p, s) == 1
    o = next(lg.events("ranking_outcome"))["payload"]
    assert o["top_ret_net"] == pytest.approx(116 / 111 - 1)              # open t+1 = 111, open t+6 = 116
    assert o["basket_ret"] == pytest.approx(np.mean([116 / 111 - 1, 0.0, 84 / 89 - 1]))
    assert o["excess"] == pytest.approx(o["top_ret_net"] - o["basket_ret"])
    assert loop.resolve_rankings(lg, p, s) == 0                          # once only
    assert lg.verify().ok


def test_paper_scoreboard_counts(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    base = {"decision_date": "2024-01-02", "odds": 0.4, "votes": {"paths": 1}, "checks_agree": 1, "checks_active": 4,
            "odds_raw": 0.4}
    h1 = lg.record_prediction({**base, "symbol": "A", "level": "HIGH"})
    lg.record_prediction({**base, "symbol": "B", "level": "LOW"})
    lg.record_prediction({**base, "symbol": "C", "level": "NO TRADE"})
    lg.record_outcome(h1, {"label": 1, "ret_net": 0.05, "r_mult": 1.9, "exit_date": "2024-01-10", "level": "HIGH"})
    sb = loop.paper_scoreboard(lg, SETTINGS)
    assert sb["predictions"] == 3 and sb["trades"]["resolved"] == 1 and sb["trades"]["open"] == 1
    assert sb["levels"]["HIGH"]["hit_rate"] == 1.0 and sb["levels"]["LOW"]["open"] == 1
    assert sb["levels"]["LOW"]["first_due"] == "2024-01-30"
    assert "far too few" in sb["note"]


def test_page_has_a_tab_per_market_and_the_disclaimer(tmp_path):
    card = {"symbol": "ABC", "level": "HIGH", "odds": 0.45, "entry_zone": [99.0, 101.0], "stop": 95.0, "target": 110.0,
            "why": "For: similar past setups mostly worked.", "checks_agree": 3, "checks_active": 4}
    mk = []
    for key, name, cur in (("nse_mirror", "India (NSE)", "₹"), ("world_us", "United States", "$")):
        m = simple_page.payload([card], None, "2026-12-04", key)
        m.update({"key": key, "name": name, "currency": cur, "locale": "en-US", "bench": "x",
                  "ranked": {"decision_date": "2026-12-04", "hold_days": 20,
                             "top": [{"rank": 1, "symbol": "XYZ", "close": 10.0, "exp_move_20d": 0.01, "mom_12_1": 0.2}]},
                  "paper": loop.paper_scoreboard(Ledger(tmp_path / f"{key}.jsonl"), SETTINGS), "rank_test": None})
        mk.append(m)
    html = simple_page.render(simple_page.page(mk, built="2026-12-18"))
    assert "India (NSE)" in html and "United States" in html and "XYZ" in html
    assert "not investment advice" in html.lower()
    assert not any(w in html.lower() for w in ("guaranteed", "sure shot", "buy now"))


@pytest.mark.slow
def test_two_markets_daily_run_end_to_end(small_market, tmp_path):
    from ce.backtest.engine import build_panel
    from ce.backtest.walkforward import holdout_start
    from ce.jobs import nightly

    base = replace(SETTINGS, data_dir=tmp_path / "data", reports_dir=tmp_path / "reports",
                   ledger_path=tmp_path / "data" / "ledger" / "ledger.jsonl", universe_size=20, candidates_per_day=8,
                   train_years_min=3)
    panel = build_panel(small_market, base)
    h = holdout_start(panel["date"], base.holdout_months)
    days = [pd.Timestamp(d) for d in sorted(d for d in panel["date"].unique() if d < h)[-23:]]
    for mkt in ("mkt_a", "mkt_b"):
        s = base.for_market(mkt)
        lg = Ledger(s.ledger_path)
        out = [nightly.run_once(small_market, panel, s, lg, d, s.cards_dir) for d in (days if mkt == "mkt_a" else days[-1:])]
        assert all(len(o["ranked_top"]) == s.rank_n for o in out)
        mc = [e["payload"] for e in lg.events("model_change")]
        assert mc and mc[0]["reason"] == "first"                         # its own first model, not the other market's
        assert (s.model_dir / "current.txt").exists()
        assert lg.verify().ok
    sa = base.for_market("mkt_a")
    la = Ledger(sa.ledger_path)
    n_pred = sum(1 for _ in la.events("prediction"))
    earlier = pd.Timestamp(sorted(d for d in panel["date"].unique() if d < days[0])[-1])
    back = nightly.run_once(small_market, panel, sa, la, earlier, sa.cards_dir)   # data went back in time
    assert back.get("older_than_ledger") and back["cards"] == 0
    assert sum(1 for _ in la.events("prediction")) == n_pred
    assert sum(1 for _ in la.events("ranking")) == len(days)
    assert sum(1 for _ in la.events("ranking_outcome")) == 2           # 23 days: the first two lists finished 21 sessions
    paper = json.loads((sa.cards_dir / f"paper_{days[-1].date()}.json").read_text())
    assert paper["ranked"]["resolved"] == 2 and paper["resolved"] > 0
    ranked = json.loads((sa.cards_dir / f"ranked_{days[-1].date()}.json").read_text())
    assert [r["rank"] for r in ranked["top"]] == list(range(1, sa.rank_n + 1)) and "universe" not in ranked
    page = nightly.write_page(base, "mkt_b")
    txt = page.read_text()
    assert "mkt_a" in txt and "mkt_b" in txt and "not investment advice" in txt.lower()


def test_resolve_flags_holes_zone_and_ended_stocks(tmp_path):
    s = replace(SETTINGS, horizon=5, cost_round_trip=0.0)
    p = _prices(30)
    d = p["date"].unique()
    holed = p[~p["date"].isin(d[12:16])]                 # 4 weekdays with no file inside the window
    ended = p[(p["symbol"] != "DOWN") | (p["date"] <= d[11])]
    lg = Ledger(tmp_path / "l.jsonl")
    card = {"decision_date": str(pd.Timestamp(d[10]).date()), "atr": 2.0, "level": "HIGH", "votes": {}, "odds": 0.4}
    lg.record_prediction({**card, "symbol": "UP", "entry_zone": [110.5, 111.5]})     # next open 111: inside
    lg.record_prediction({**card, "symbol": "FLAT", "entry_zone": [101.0, 102.0]})   # next open 100: outside
    assert loop.resolve(lg, holed, s) == 2
    out = {e["payload"]["prediction"]: e["payload"] for e in lg.events("outcome")}
    preds = {e["payload"]["symbol"]: e["hash"] for e in lg.events("prediction")}
    assert out[preds["UP"]]["entry_in_zone"] and not out[preds["FLAT"]]["entry_in_zone"]
    assert out[preds["UP"]]["data_gap_weekdays"] == 4
    sb = loop.paper_scoreboard(lg, s)
    assert sb["left_out_for_data_holes"] == 2 and sb["trades"]["resolved"] == 0 and sb["opened_outside_zone"] == 1
    # a stock that stopped trading closes at its last bar once the market has gone a full horizon past it
    lg2 = Ledger(tmp_path / "l2.jsonl")
    lg2.record_prediction({**card, "symbol": "DOWN", "entry_zone": [0, 1e9]})
    assert loop.resolve(lg2, ended[ended["date"] <= d[15]], s) == 0
    assert loop.resolve(lg2, ended, s) == 1
    o = next(lg2.events("outcome"))["payload"]
    assert o["stock_ended"] and o["exit_date"] == str(pd.Timestamp(d[11]).date())


def test_scoreboard_leaves_out_cards_made_just_after_a_data_hole(tmp_path):
    lg = Ledger(tmp_path / "l.jsonl")
    base = {"decision_date": "2024-01-02", "odds": 0.4, "votes": {}, "level": "HIGH", "symbol": "A"}
    h1 = lg.record_prediction({**base, "data_gap_recent": 4})
    h2 = lg.record_prediction({**base, "symbol": "B", "data_gap_recent": 0})
    for h in (h1, h2):
        lg.record_outcome(h, {"label": 0, "ret_net": -0.02, "r_mult": -1.1, "exit_date": "2024-01-10", "level": "HIGH"})
    sb = loop.paper_scoreboard(lg, SETTINGS)
    assert sb["trades"]["resolved"] == 1 and sb["left_out_for_data_holes"] == 1
