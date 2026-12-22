"""The live forward record at the top of each market: read from the ledger's ranking and ranking_outcome events only,
kept apart from the past test ("Past test, not live"), "too early to judge" below 30 closed picks, the honest headline,
Brazil shown as historical only, and the one-command daily run."""
import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.app import simple_page as sp
from ce.config import SETTINGS
from ce.jobs import nightly
from ce.learning import loop
from ce.ledger.ledger import Ledger

from test_simple_page import BANNED, _card, _market, main_text


def _ledger(tmp_path, n_lists=3, closed=2, rets=(0.05, -0.02), index_ret=0.01, n_top=10):
    lg = Ledger(tmp_path / "l.jsonl")
    hashes = []
    for i in range(n_lists):
        top = [{"rank": k + 1, "symbol": f"S{k}"} for k in range(n_top)]
        hashes.append(lg.append("ranking", {"decision_date": f"2026-12-0{i + 1}", "hold_days": 20, "top": top,
                                            "universe": [r["symbol"] for r in top]})["hash"])
    for h in hashes[:closed]:
        per = {f"S{k}": rets[k % len(rets)] for k in range(n_top)}
        lg.append("ranking_outcome", {"ranking": h, "decision_date": "x", "exit_date": "y", "data_gap_weekdays": 0,
                                      "top_ret_net": float(np.mean(list(per.values()))), "basket_ret": 0.0,
                                      "excess": 0.0, "index_ret": index_ret, "per_symbol": per, "n_basket": n_top})
    return lg


def test_live_record_counts_from_the_ledger_only(tmp_path):
    L = loop.live_record(_ledger(tmp_path), SETTINGS)
    assert L["since"] == "2026-12-01" and L["lists_logged"] == 3 and L["lists_closed"] == 2 and L["lists_open"] == 1
    assert L["picks_logged"] == 30 and L["picks_closed"] == 20 and L["picks_open"] == 10
    assert L["hit_rate"] == pytest.approx(0.5) and L["avg_ret_net"] == pytest.approx(0.015)
    assert L["avg_top_ret_vs_index"] == pytest.approx(0.015) and L["avg_index_ret"] == pytest.approx(0.01)
    assert L["beat_index"] == 1.0 and L["too_early"]                      # 20 closed picks < 30
    assert not loop.live_record(_ledger(tmp_path / "b", n_lists=4, closed=4), SETTINGS)["too_early"]
    empty = loop.live_record(Ledger(tmp_path / "none.jsonl"), SETTINGS)
    assert empty["lists_logged"] == 0 and empty["since"] is None and empty["too_early"]


def test_ranking_outcome_records_the_index(tmp_path):
    s = replace(SETTINGS, rank_every=5, cost_round_trip=0.0)
    d = pd.bdate_range("2024-01-01", periods=30)
    px = 100 + np.arange(30.0)
    p = pd.DataFrame({"symbol": "UP", "date": d, "open": px, "high": px + 1, "low": px - 1, "close": px})
    idx = pd.DataFrame({"date": d, "close": 200 + np.arange(30.0)})          # no opens: close to close
    lg = Ledger(tmp_path / "l.jsonl")
    lg.append("ranking", {"decision_date": str(d[10].date()), "hold_days": 5, "cost_round_trip": 0.0,
                          "top": [{"rank": 1, "symbol": "UP"}], "universe": ["UP"]})
    assert loop.resolve_rankings(lg, p, s, idx) == 1
    o = next(lg.events("ranking_outcome"))["payload"]
    assert o["index_ret"] == pytest.approx(215 / 210 - 1)                 # close of t, close before the exit open t+6


def _with_live(m, L):
    m["live"] = L
    return m


def _live_html(html):
    return re.search(r'<section class="live".*?</section>', html, re.S).group(0)


def test_live_and_past_numbers_are_kept_apart(tmp_path):
    L = loop.live_record(_ledger(tmp_path), SETTINGS)
    html = sp.render(sp.page([_with_live(_market([_card("AAA", "HIGH", 0.45)]), L)], built="2026-12-05"))
    live = _live_html(html)
    assert "Live record" in live and "not a past test" in live and "20 closed" in live and "10 still open" in live
    assert "+1.50%" in live and "+1.0%" in live                            # live average and the index over the lists
    for past in ("36 in 100", "−0.21%", "884", "a year", "2015"):           # backtest numbers never in the live box
        assert past not in live, past
    txt = main_text(html)
    assert "Past test, not live" in txt
    assert html.index('<section class="live"') < html.index("<h2>Today's picks") < html.index('<h3 class="past">')


@pytest.mark.parametrize("closed,expect", [(0, "Too early to judge: no pick has closed yet"),
                                           (1, "Too early to judge: only 10 picks have closed"),
                                           (4, None)])
def test_too_early_message(tmp_path, closed, expect):
    L = loop.live_record(_ledger(tmp_path, n_lists=4, closed=closed), SETTINGS)
    txt = main_text(sp.render(sp.page([_with_live(_market([]), L)], built="2026-12-05")))
    if expect:
        assert expect in txt
    else:
        assert "Too early to judge" not in txt and "40 picks have closed" in txt
    # no ledger at all: still says plainly that it is too early
    assert "Too early to judge" in main_text(sp.render(sp.page([_market([])])))


def _brazil(tmp_path):
    s = replace(SETTINGS, data_dir=tmp_path / "data", reports_dir=tmp_path / "rep",
                ledger_path=tmp_path / "data" / "ledger" / "ledger.jsonl")
    (s.reports_dir / "compare").mkdir(parents=True)
    model = {"cagr": 0.152, "max_dd": -0.456, "start": "2005-01-17", "end": "2019-11-27", "basket_cagr": 0.133,
             "basket_max_dd": -0.552, "vs_basket": {"cagr": 0.005, "t": 0.15}}
    (s.reports_dir / "compare" / "mr_br2.json").write_text(json.dumps({"books": {"cost_0.004": {"model": model}}}))
    return s


def test_brazil_is_marked_historical_with_no_live_picks(tmp_path):
    s = _brazil(tmp_path)
    m = nightly.historical_payload(s, "world_br")
    assert m["historical"] and m["cards"] == [] and m["live"] is None
    m["cards"] = [_card("PETR4", "HIGH", 0.6)]                            # even if cards slipped in, none are shown
    html = sp.render(sp.page([_market([_card("AAA", "HIGH", 0.45)]), m], built="2026-12-22"))
    panel = html[html.index('<section class="panel" id="p1"'):html.index("</main>")]
    ptxt = main_text(panel)
    assert "Brazil (historical)" in html and "historical only" in ptxt.lower() and "no live picks" in ptxt
    assert "PETR4" not in panel and "Today's picks" not in ptxt and "Live record" not in ptxt
    assert "Past test, not live" in ptxt and "15.2%" in ptxt and "13.3%" in ptxt
    assert "luck" in ptxt                                                  # the gap over the basket is within luck
    # the daily page always carries Brazil as a historical tab when its past test is on disk
    out = nightly.write_page(s)
    assert "Brazil (historical)" in out.read_text()


def test_headlines_are_honest_and_on_the_page(tmp_path):
    for key in ("nse_mirror", "world_us", "world_br"):
        h = nightly.MARKETS[key]["headline"]
        assert h.endswith(".") and h.count(". ") == 0                     # one sentence
        assert "past test" in h.lower() and not any(w in h.lower() for w in BANNED)
    m = _market([_card("AAA", "HIGH", 0.45)])
    m["headline"] = nightly.MARKETS["nse_mirror"]["headline"]
    txt = main_text(sp.render(sp.page([m])))
    assert "has not beaten simply holding the Nifty 50" in txt


def test_whole_page_disclaimer_and_no_banned_words(tmp_path):
    s = _brazil(tmp_path)
    L = loop.live_record(_ledger(tmp_path), SETTINGS)
    us = _with_live(_market([_card("ZZZ", "LOW", 0.4, why="sure-shot, guaranteed, buy now")], key="world_us",
                            name="United States", bench="US index"), L)
    html = sp.render(sp.page([_with_live(_market([]), L), us, nightly.historical_payload(s, "world_br")]))
    assert sp.NOTICE in main_text(html) and "Research only, not investment advice. Paper trading only." in html
    low = html.lower()
    assert not any(w in low for w in BANNED)
    assert "<script" not in low


def test_daily_runs_what_it_can_and_writes_the_page(tmp_path, monkeypatch):
    s = _brazil(tmp_path)
    for v in ("CE_MIRROR", "CE_US_MIRROR"):
        monkeypatch.delenv(v, raising=False)
    res = nightly.daily(s)
    assert set(res["markets"]) == {"nse_mirror", "world_us"}
    assert all("skipped" in r for r in res["markets"].values()) and res["ok"]
    html = (s.reports_dir / "today.html").read_text()
    assert res["page"].endswith("today.html") and "Brazil (historical)" in html
    assert "Research only, not investment advice. Paper trading only." in html
