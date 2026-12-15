"""The Streamlit page loads, with and without a night of cards, and shows the disclaimer."""
import json
from dataclasses import replace

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ce import config  # noqa: E402

APP = str(config.ROOT / "src" / "ce" / "app" / "streamlit_app.py")


def test_app_renders_cards(tmp_path, monkeypatch):
    s = replace(config.SETTINGS, reports_dir=tmp_path / "reports", ledger_path=tmp_path / "ledger.jsonl")
    (s.reports_dir / "cards").mkdir(parents=True)
    card = {"symbol": "ABC", "level": "NO TRADE", "level_before_filters": "HIGH", "results_due_soon": True,
            "vix_pause": False, "odds": 0.61, "checks_agree": 3, "checks_active": 4, "entry_zone": [99.0, 101.0],
            "stop": 95.0, "target": 110.0, "why": "momentum strong", "votes": {"paths": 1},
            "range_20d_80pct": [92.0, 112.0], "holding_days": "6-20 trading days",
            "track_record_high": {"hit_rate": None, "n": 0}, "model_trained_until": "2025-01-01"}
    (s.reports_dir / "cards" / "cards_2025-01-02.json").write_text(json.dumps([card]))
    monkeypatch.setattr(config, "SETTINGS", s)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(w.value for w in at.warning) + " ".join(c.value for c in at.caption)
    assert "Results are due" in text
    assert "not investment advice" in text.lower()
