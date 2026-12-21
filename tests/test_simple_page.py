"""The plain daily page: Strong / Watch / Skip labels, the disclaimer on every page, no banned words, no jargon outside
the Details toggles, an honest verdict, and the empty-day case."""
import re
from html.parser import HTMLParser

import pytest

from ce.app import simple_page as sp

BANNED = ("guaranteed", "sure shot", "sure-shot", "buy now", "risk-free", "risk free")
JARGON = re.compile(r"\bATR\b|R-multiple|\bAUC\b|\bECE\b|\bCAGR\b|[+\-−]?\d+(?:\.\d+)?R\b")


class _MainText(HTMLParser):
    """Visible text outside <details>, <style>, <script> and <head>: what a reader sees without opening anything."""

    def __init__(self):
        super().__init__()
        self.depth, self.skip, self.out = 0, 0, []

    def handle_starttag(self, tag, attrs):
        if tag == "details":
            self.depth += 1
        elif tag in ("style", "script", "title"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag == "details":
            self.depth -= 1
        elif tag in ("style", "script", "title"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.depth and not self.skip:
            self.out.append(data)


def main_text(html: str) -> str:
    p = _MainText()
    p.feed(html)
    return " ".join(" ".join(p.out).split())


def _card(sym, level, odds, why="For: similar past setups mostly worked."):
    return {"symbol": sym, "level": level, "odds": odds, "entry_zone": [99.0, 101.0], "stop": 97.0, "target": 104.0,
            "holding_days": "3-20 trading days", "why": why, "checks_agree": 2, "checks_active": 4, "close": 100.0,
            "range_20d_80pct": [90.0, 110.0]}


REP = {"period": ["2015-06-22", "2025-11-04"],
       "levels": {"HIGH": {"n": 3611, "hit_rate": 0.36, "avg_R": -0.11, "avg_ret_net": -0.0021, "avg_hold_days": 5.0},
                  "LOW": {"n": 200, "hit_rate": 0.365, "avg_R": -0.05, "avg_ret_net": 0.0006}},
       "calibration": {"ece_pp": 2.98, "table": [{"mean_pred": 0.3, "hit_rate": 0.31, "n": 100}]},
       "portfolio": {"HIGH": {"cagr": -0.037, "bench_cagr": 0.127, "max_dd": -0.34, "bench_max_dd": -0.36,
                              "trades": 884, "curve": [["2015-06-22", 1.0, 1.0], ["2025-11-04", 0.7, 3.5]]}},
       "gate": {"v1.0": {"hit_rate_high>=55%": False, "beats_nifty_after_costs": False}, "v1.0_pass": False},
       "settings": {"cost_round_trip": 0.004}, "folds": [{"breakeven": 0.365}]}
RANK = {"start": "2015-06-22", "end": "2025-11-17", "cagr": 0.115, "max_dd": -0.47, "basket_cagr": 0.092, "t": 0.4,
        "index_cagr": 0.128, "index_max_dd": -0.36, "alpha_per_year": -0.02, "alpha_t": -0.46, "trades": 2037}


def _market(cards, rep=REP, rank=RANK, as_of="2026-12-04", key="nse_mirror", name="India (NSE)", bench="Nifty 50"):
    m = sp.payload(cards, rep, as_of if cards else None, "test data", "")
    m.update({"key": key, "name": name, "currency": "₹", "locale": "en-IN", "bench": bench, "rank_test": rank,
              "ranked": {"decision_date": as_of, "hold_days": 20,
                         "top": [{"rank": 1, "symbol": "RANKED1", "close": 10.0, "exp_move_20d": 0.01, "mom_12_1": 0.2}]},
              "paper": None})
    return m


def _page(*markets, built="2026-12-05"):
    return sp.render(sp.page(list(markets), built=built))


@pytest.mark.parametrize("level,label", [("HIGH", "Strong"), ("LOW", "Watch"), ("NO TRADE", "Skip"),
                                         ("no trade", "Skip"), ("NO_TRADE", "Skip"), (None, "Skip"), ("??", "Skip")])
def test_plain_labels(level, label):
    assert sp.plain_label(level) == label


def test_cards_show_plain_labels_and_odds_in_100():
    html = _page(_market([_card("AAA", "HIGH", 0.45), _card("BBB", "LOW", 0.38), _card("CCC", "NO TRADE", 0.27)]))
    txt = main_text(html)
    for w in ("Strong", "Watch", "Skip", "about 45 in 100", "about 38 in 100", "about 27 in 100", "Entry zone", "Stop",
              "Target", "For: similar past setups mostly worked."):
        assert w in txt
    for lv in ("HIGH", "NO TRADE"):                       # the engine's levels only appear inside Details
        assert lv not in txt
    assert txt.index("AAA") < txt.index("BBB") < txt.index("CCC")        # Strong first


def test_top_ten_only():
    cards = [_card(f"S{i:02d}", "NO TRADE", 0.3 - i / 1000) for i in range(15)]
    txt = main_text(_page(_market(cards)))
    assert "S09" in txt and "S10" not in txt


def test_disclaimer_always_present():
    pages = [_page(_market([_card("AAA", "HIGH", 0.45)])), _page(_market([])), sp.render(sp.page([])),
             sp.render(sp.payload([], None, None))]
    for html in pages:
        assert sp.NOTICE == "Research only, not investment advice. Paper trading only."
        assert sp.NOTICE in main_text(html)
        assert "not investment advice" in html.lower()


def test_no_banned_words_even_if_the_engine_writes_them():
    bad = _card("AAA", "HIGH", 0.45, why="Guaranteed sure shot, buy now!")
    html = _page(_market([bad, _card("BBB", "LOW", 0.38)]), _market([], key="world_us", name="United States"))
    low = html.lower()
    assert not any(w in low for w in BANNED)


def test_no_jargon_on_the_main_view():
    jargon_why = _card("AAA", "HIGH", 0.45, why="Stop is 1 ATR away; expected +0.4R, AUC 0.53.")
    html = _page(_market([jargon_why, _card("BBB", "LOW", 0.38)]))
    txt = main_text(html)
    assert not JARGON.search(txt), JARGON.search(txt)
    assert "ATR" in html and "ECE" in html                  # still there for experienced users, behind Details
    assert "<details" in html and "Details" in html


def test_empty_day():
    html = _page(_market([]))
    txt = main_text(html)
    assert "No picks today" in txt
    assert "How it has done" in txt and "How to use this" in txt
    assert "No picks today" in main_text(sp.render(sp.page([])))


def test_honest_verdict_when_nothing_beats_the_index():
    txt = main_text(_page(_market([_card("AAA", "HIGH", 0.45)])))
    assert "So far this has not beaten simply holding the Nifty 50" in txt
    for w in ("36 in 100", "−0.21%", "a year", "worst fall", "884"):   # hit rate, average after costs, vs index, trades
        assert w in txt


def test_verdict_cases():
    beat = dict(RANK, cagr=0.21, index_cagr=0.11, alpha_t=1.4)
    text, edge = sp.verdict(_market([], rank=beat))
    assert "not beaten" in text and "luck" in text and not edge
    text, edge = sp.verdict(_market([], rank=dict(beat, alpha_t=3.0)))
    assert not edge  # the daily picks still lose to the index
    text, edge = sp.verdict(_market([], rep=None, rank=None))
    assert "no evidence" in text and not edge


def test_stale_prices_are_flagged():
    fresh = main_text(_page(_market([_card("AAA", "LOW", 0.38)]), built="2026-12-05"))
    old = main_text(_page(_market([_card("AAA", "LOW", 0.38)]), built="2026-12-21"))
    assert "prices from the close of Fri 4 Dec 2026" in fresh and "days old" not in fresh
    assert "17 days old" in old and "Do not use these levels today" in old


def test_tabs_are_buttons_and_page_is_self_contained():
    html = _page(_market([_card("AAA", "HIGH", 0.45)]),
                 _market([_card("ZZZ", "LOW", 0.4)], key="world_us", name="United States", bench="S&P"))
    assert '<label for="mk0">India (NSE)</label>' in html and '<label for="mk1">United States</label>' in html
    assert "prefers-color-scheme:dark" in html
    assert "<script" not in html and "http://" not in html and "https://" not in html
    assert "RANKED1" in html                                # the ranked top 10 list is kept, behind Details


def test_indian_money_grouping():
    assert sp._money(1234567.891, "₹", "en-IN") == "₹12,34,567.89"
    assert sp._money(1234567.891, "$", "en-US") == "$1,234,567.89"
    assert sp._money(None) == "n/a"


def test_survivorship_warning_on_main_view():
    m = _market([_card("AAA", "LOW", 0.4)], key="world_us", name="United States")
    m["source"] = "per-stock CSVs. SURVIVORSHIP-BIASED: only stocks still listed."
    txt = main_text(_page(m))
    assert "only include companies that are still listed today" in txt
    assert "still listed today" not in main_text(_page(_market([_card("AAA", "LOW", 0.4)])))
