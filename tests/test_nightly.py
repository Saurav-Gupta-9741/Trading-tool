"""Smoke test of the nightly paper-trading loop on a small synthetic market: train, predict, log, resolve, verify.
Also checks that a results date turns a HIGH or LOW card into NO TRADE, and that the card never claims certainty."""
import json
from dataclasses import replace

import pandas as pd
import pytest

from ce.backtest.engine import build_panel
from ce.backtest.walkforward import holdout_start
from ce.config import SETTINGS
from ce.jobs import nightly
from ce.learning import loop
from ce.ledger.ledger import Ledger

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def setup(small_market, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nightly")
    s = replace(SETTINGS, data_dir=tmp / "data", reports_dir=tmp / "reports", ledger_path=tmp / "data" / "ledger.jsonl",
                universe_size=20, candidates_per_day=8, train_years_min=3)
    panel = build_panel(small_market, s)
    h = holdout_start(panel["date"], s.holdout_months)
    days = sorted(d for d in panel["date"].unique() if d < h)[-25:]
    return s, panel, [pd.Timestamp(d) for d in days]


def test_nightly_loop_end_to_end(small_market, setup):
    s, panel, days = setup
    ledger = Ledger(s.ledger_path)
    out = [nightly.run_once(small_market, panel, s, ledger, d, s.reports_dir / "cards") for d in days]
    assert all(o["cards"] == s.candidates_per_day for o in out)
    assert sum(o["resolved"] for o in out) > 0          # day-1 predictions resolve once their 20-day window passes
    v = ledger.verify()
    assert v.ok and v.lines > 0
    kinds = {e["kind"] for e in ledger.events()}
    assert {"model_change", "prediction", "outcome"} <= kinds
    cards = json.loads((s.reports_dir / "cards" / f"cards_{days[-1].date()}.json").read_text())
    for c in cards:
        assert c["level"] in ("HIGH", "LOW", "NO TRADE") and 0 <= c["odds"] <= 1
        assert c["stop"] < c["entry_zone"][0] <= c["entry_zone"][1] < c["target"]
        assert c["disclaimer"] and "not investment advice" in c["disclaimer"].lower()
    txt = (s.reports_dir / "cards" / f"cards_{days[-1].date()}.txt").read_text().lower()
    assert not any(w in txt for w in ("guaranteed", "sure shot", "buy now"))
    # A rerun of the same day adds no second set of predictions.
    n_pred = sum(1 for _ in ledger.events("prediction"))
    again = nightly.run_once(small_market, panel, s, ledger, days[-1], s.reports_dir / "cards")
    assert again.get("already_predicted") and sum(1 for _ in ledger.events("prediction")) == n_pred


def test_results_blackout_on_cards(small_market, setup):
    s, panel, days = setup
    d = days[-1]
    lm = loop.load_live(s)
    prices = small_market["prices"][small_market["prices"]["date"] <= d]
    scratch = Ledger(s.data_dir / "scratch.jsonl")
    base = loop.predict_day(panel[panel["date"] <= d], lm, prices, s, scratch, d, log_it=False)
    cal = pd.DataFrame({"symbol": base["symbol"], "date": d + pd.offsets.BDay(1)})
    blocked = loop.predict_day(panel[panel["date"] <= d], lm, prices, s, scratch, d, log_it=False, results_calendar=cal)
    assert blocked["results_due_soon"].all()
    assert (blocked["level"] == "NO TRADE").all()
    assert (blocked["level_before_filters"].to_numpy() == base["level"].to_numpy()).all()
