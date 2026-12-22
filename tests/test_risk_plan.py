"""The risk plan on each pick card: share counts within the user's own loss limit (costs, rounding, blocks), the
message while the settings are unset, the simulated odds with a reliability line, the disclaimer and no banned words."""
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.app import simple_page as sp
from ce.config import SETTINGS
from ce.models.paths import path_outcomes
from ce.risk import plan
from test_simple_page import BANNED, _card, _market, _page, main_text

CAL_BAD = {"target_first": {"n": 1000, "base_rate": 0.35, "brier": 0.242, "brier_base": 0.228, "skill": -0.06,
                            "bins": [{"lo": 0.3, "hi": 0.4, "n": 600, "pred": 0.35, "actual": 0.35},
                                     {"lo": 0.4, "hi": 0.5, "n": 400, "pred": 0.44, "actual": 0.33}]}}
CAL_GOOD = {"target_first": {**CAL_BAD["target_first"], "brier": 0.20, "skill": 0.12}}
ODDS = {"target_first": 0.42, "stop_first": 0.55, "neither": 0.03, "paths": 1000}


# ------------------------------------------------------------------------------------------------ sizing math
def test_shares_round_down_and_include_costs():
    z = plan.size_position(100, 95, 10_000, 100, cost=0.003)
    loss = 100 * 1.0015 - 95 * 0.9985            # half the cost on buying, half on selling
    assert z["status"] == "ok"
    assert z["loss_per_share"] == pytest.approx(loss)
    assert z["shares"] == math.floor(100 / loss) == 18        # 18.9 -> 18; without costs it would be 20
    assert z["at_risk"] == pytest.approx(18 * loss) and z["at_risk"] <= 100
    assert z["position"] == pytest.approx(18 * 100 * 1.0015)


def test_exact_fit_is_not_rounded_away():
    z = plan.size_position(100, 90, 100_000, 10 * (100 - 90), cost=0.0)
    assert z["shares"] == 10


def test_block_when_one_share_loses_more_than_the_limit():
    z = plan.size_position(100, 50, 10_000, 10)
    assert z["status"] == "blocked_loss" and "shares" not in z


def test_block_when_one_share_costs_more_than_the_account():
    z = plan.size_position(20_000, 19_000, 10_000, 5_000)
    assert z["status"] == "blocked_account" and "shares" not in z


def test_account_caps_the_size():
    z = plan.size_position(100, 99, 1_000, 500)
    assert z["status"] == "capped" and z["shares"] == math.floor(1_000 / 100.15) == 9
    assert z["position"] <= 1_000


def test_unset_and_bad_levels():
    assert plan.size_position(100, 95, None, 100)["status"] == "unset"
    assert plan.size_position(100, 95, 10_000, None)["status"] == "unset"
    assert plan.size_position(100, 101, 10_000, 100)["status"] == "bad_levels"


def test_max_loss_as_amount_or_percent():
    assert plan.parse_max_loss("500", 10_000) == 500
    assert plan.parse_max_loss("1%", 50_000) == pytest.approx(500)
    assert plan.parse_max_loss("1%", None) is None
    assert plan.parse_max_loss("", 10_000) is None and plan.parse_max_loss("abc", 10_000) is None


def test_settings_from_file_per_market_and_flags(tmp_path):
    f = tmp_path / "risk.toml"
    f.write_text('account_size = 10000\nmax_loss_per_trade = "2%"\n[world_us]\naccount_size = 20000\n')
    assert plan.load_risk("nse_mirror", path=f).max_loss == pytest.approx(200)
    us = plan.load_risk("world_us", path=f)
    assert us.account_size == 20000 and us.max_loss == pytest.approx(400) and us.ready
    s = replace(SETTINGS, account_size=5000.0, max_loss_per_trade="50")
    assert plan.load_risk("world_us", s=s, path=f).max_loss == 50
    assert not plan.load_risk("x", path=tmp_path / "missing.toml").ready
    assert SETTINGS.account_size is None and SETTINGS.max_loss_per_trade is None     # unset by default


def test_card_sizing_uses_the_top_of_the_entry_zone():
    r = plan.RiskSettings(10_000, 100, "100", 0.003)
    p = plan.plan_for_card(_card("A", "HIGH", 0.4), r)
    assert p["entry"] == 101.0 and p["stop"] == 97.0
    assert p["size"]["shares"] == math.floor(100 / (101 * 1.0015 - 97 * 0.9985))


# ------------------------------------------------------------------------------------------------ simulated odds
def test_path_outcomes_sum_to_one_and_use_only_past_bars():
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    o, h, l = c * 1.001, c * 1.01, c * 0.99
    t, s_, x = path_outcomes(o, h, l, c, 2.0, 20, 2.0, 1.0, np.random.default_rng(1), n=500)
    assert t + s_ + x == pytest.approx(1.0) and 0 < t < 1 and 0 < s_ < 1
    assert all(math.isnan(v) for v in path_outcomes(o[:30], h[:30], l[:30], c[:30], 2.0, 20, 2.0, 1.0,
                                                    np.random.default_rng(1)))


def test_add_path_odds_ignores_later_prices():
    rng = np.random.default_rng(3)
    d = pd.bdate_range("2024-01-01", periods=320)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 320)))
    px = pd.DataFrame({"date": d, "symbol": "A", "open": c, "high": c * 1.01, "low": c * 0.99, "close": c})
    card = {"symbol": "A", "decision_date": str(d[299].date()), "atr": 2.0}
    a = plan.add_path_odds([dict(card)], px, SETTINGS)[0]["path_odds"]
    px2 = px.copy()
    px2.loc[300:, ["open", "high", "low", "close"]] *= 3       # change the future only
    b = plan.add_path_odds([dict(card)], px2, SETTINGS)[0]["path_odds"]
    assert a == b


def test_real_outcome_three_ways_and_calibration():
    df = pd.DataFrame({"label": [1, 0, 0], "entry": [100, 100, 100], "exit": [104, 98.5, 100.5], "atr": [2, 1.5, 2]})
    assert list(plan.real_outcome(df)) == ["target", "stop", "neither"]
    c = plan.calibration(np.array([0.2, 0.2, 0.8, 0.8]), np.array([0, 0, 1, 1]))
    assert c["brier"] < c["brier_base"] and len(c["bins"]) == 2 and c["base_rate"] == 0.5


# ------------------------------------------------------------------------------------------------ the page
def _risk_market(cards, risk=None, cal=CAL_BAD):
    m = _market(cards)
    m["risk"] = (risk or plan.RiskSettings()).as_dict()
    m["path_check"] = cal
    return m


def test_unset_settings_show_levels_and_the_message_but_no_share_count():
    h = _page(_risk_market([{**_card("A", "HIGH", 0.4), "path_odds": ODDS}]))
    t = main_text(h)
    assert plan.UNSET_MSG in t
    assert "Exits fixed now, before any entry: stop ₹97.00, target ₹104.00" in t
    assert "Paper size" not in t and "If the stop is hit you lose" not in t and "Too big for" not in t


def test_set_settings_show_shares_and_money_at_risk():
    r = plan.load_risk(account_size=10_000, max_loss="1%", path=__import__("pathlib").Path("/nonexistent"))
    t = main_text(_page(_risk_market([{**_card("A", "HIGH", 0.4), "path_odds": ODDS}], r)))
    n = math.floor(100 / (101 * 1.0015 - 97 * 0.9985))
    assert f"Paper size: at most {n} shares" in t and "If the stop is hit you lose about ₹" in t
    assert plan.UNSET_MSG not in t


def test_blocked_card_is_flagged():
    r = plan.RiskSettings(10_000, 1.0, "1", 0.003)
    t = main_text(_page(_risk_market([_card("A", "HIGH", 0.4)], r)))
    assert "Too big for your limit" in t and "No trade." in t


def test_odds_in_100_and_reliability_line_per_market():
    t = main_text(_page(_risk_market([{**_card("A", "HIGH", 0.4), "path_odds": ODDS}])))
    assert "target first about 42 in 100, stop first about 55 in 100, neither about 3 in 100" in t
    assert "In past tests, when this said about 44 in 100, the target came first about 33 in 100." in t
    assert "no better than simply assuming the usual rate (about 35 in 100)" in t
    good = main_text(_page(_risk_market([{**_card("A", "HIGH", 0.4), "path_odds": ODDS}], cal=CAL_GOOD)))
    assert "In past tests" in good and "no better than" not in good
    none = main_text(_page(_risk_market([{**_card("A", "HIGH", 0.4), "path_odds": ODDS}], cal=None)))
    assert "have not been checked against real results" in none


def test_disclaimer_and_no_banned_words_with_the_plan():
    r = plan.RiskSettings(10_000, 100, "100", 0.003)
    h = _page(_risk_market([{**_card("A", "HIGH", 0.4), "path_odds": ODDS}, _card("B", "NO TRADE", 0.2)], r))
    assert sp.DISCLAIMER in h and sp.NOTICE in h
    low = main_text(h).lower()
    assert not any(b in low for b in BANNED)
    assert "Skip: no trade, so no share count." in main_text(h)
