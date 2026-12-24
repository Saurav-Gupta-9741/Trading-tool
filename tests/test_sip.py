"""Monthly investing (SIP): XIRR on known cases, no look-ahead, past ranges, the page tab's disclaimer and wording."""
import numpy as np
import pandas as pd
import pytest

from ce.app import simple_page as sp
from ce.plans import sip

BANNED = ("guaranteed", "guarantee", "sure shot", "sure-shot", "buy now", "risk-free", "risk free")


def _prices(years=12, start="2010-01-01", drift=0.10, vol=0.18, seed=0):
    d = pd.bdate_range(start, periods=years * 252)
    r = np.random.default_rng(seed).normal(drift / 252, vol / np.sqrt(252), len(d))
    return pd.Series(100 * np.exp(np.cumsum(r)), index=d)


def test_xirr_known_cases():
    assert sip.xirr(["2020-01-01", "2021-01-01"], [-100, 110]) == pytest.approx(1.1 ** (365 / 366) - 1, abs=1e-6)
    assert sip.xirr(["2021-01-01", "2022-01-01"], [-100, 110]) == pytest.approx(0.10, abs=1e-6)
    assert sip.xirr(["2021-01-01", "2023-01-01"], [-100, 121]) == pytest.approx(0.10, abs=1e-6)
    # two deposits of 100, a year apart, worth 210 a year after the second: (1+r)^2*100 + (1+r)*100 = 210 -> r ~ 3.28%
    r = sip.xirr(["2021-01-01", "2022-01-01", "2023-01-01"], [-100, -100, 210])
    assert 100 * (1 + r) ** 2 + 100 * (1 + r) == pytest.approx(210, rel=1e-6)
    assert sip.xirr(["2021-01-01", "2022-01-01"], [-100, -5]) is None


def test_flat_prices_lose_only_the_cost():
    p = pd.Series(50.0, index=pd.bdate_range("2015-01-01", "2020-12-31"))
    s = sip.simulate(p, 1000, "2015-01-01")
    assert s["months"] == 72 and s["invested"] == 72000
    assert s["value"] == pytest.approx(72000 * (1 - sip.COST))
    assert s["xirr"] < 0 and s["xirr"] > -0.01
    assert s["index_max_drop"] == 0


def test_simulate_buys_first_trading_day_each_month():
    p = _prices(3)
    s = sip.simulate(p, 100, "2010-03-15")
    buys = sip.monthly_buy_days(p[p.index >= "2010-03-15"])
    units = (100 * (1 - sip.COST) / buys).sum()
    assert s["value"] == pytest.approx(units * p.iloc[-1])
    assert s["months"] == len(buys)


def test_no_look_ahead():
    p = _prices(14)
    cut = pd.Timestamp("2019-06-30")
    early = p[p.index <= cut]
    assert sip.simulate(early, 100, "2012-01-01") == sip.simulate(p, 100, "2012-01-01", end=cut)
    for y in (3, 5):
        a, b = sip.windows(early, y), sip.windows(p, y)
        assert len(b) > len(a) > 0
        pd.testing.assert_frame_equal(a, b.iloc[:len(a)].reset_index(drop=True))
        assert (b["end"].iloc[:len(a)] <= cut).all()


def test_past_ranges_shape():
    rg = sip.past_ranges(_prices(14))
    assert [r["years"] for r in rg] == [3, 5, 10]
    for r in rg:
        assert r["n"] > 0 and r["worst"] <= r["middle"] <= r["best"] and 0 <= r["share_below"] <= 1
    assert sip.past_ranges(_prices(2))[0]["n"] == 0


def _sip_payload(tmp_path):
    for key, seed in (("nse_mirror", 1), ("world_us", 2)):
        p = _prices(13, seed=seed)
        (tmp_path / "clean" / key).mkdir(parents=True)
        pd.DataFrame({"date": p.index, "close": p.values}).to_parquet(tmp_path / "clean" / key / "index.parquet")
    return sip.plan_payload(tmp_path)


def test_plan_payload_and_page_tab(tmp_path):
    d = _sip_payload(tmp_path)
    assert [m["key"] for m in d["markets"]] == ["nse_mirror", "world_us"]       # Brazil missing on disk: left out
    assert d["markets"][0]["example"] == 5000 and d["markets"][1]["example"] == 100
    html = sp.render(sp.page([], sip=d))
    assert sp.SIP_TAB in html and "In past years" in html and "XIRR" in html
    assert "Research only, not investment advice. Paper trading only." in html
    assert "General education, not advice" in html and "done better than its stock picks" in html
    assert "₹5,000 a month" in html and "$100 a month" in html
    assert "<script" not in html and "https://" not in html
    low = html.lower()
    for w in BANNED:
        assert w not in low
    assert not sp.BANNED.search(html)
    for w in ("will reach", "will rise", "expected return", "forecast:"):
        assert w not in low


def test_page_without_sip_is_unchanged():
    html = sp.render(sp.page([]))
    assert sp.SIP_TAB not in html


def test_plan_text_has_no_banned_words():
    text = " ".join([sip.HONEST_NOTE, *sip.LONG_TERM_FIRST, *sp.SIP_HOW, sp.SIP_HOW_TO,
                     *(" ".join(r.values()) for r in sip.LONG_TERM_MIX),
                     *(m["note"] + m["index"] for m in sip.MARKETS.values())])
    assert not sp.BANNED.search(text)
