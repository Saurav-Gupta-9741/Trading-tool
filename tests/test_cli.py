"""The locked holdout cannot be opened by accident, nor twice."""
from dataclasses import replace

import pytest

from ce import cli
from ce.ledger.ledger import Ledger


@pytest.fixture
def tmp_settings(tmp_path, monkeypatch):
    s = replace(cli.SETTINGS, ledger_path=tmp_path / "ledger.jsonl", reports_dir=tmp_path / "reports",
                data_dir=tmp_path / "data")
    monkeypatch.setattr(cli, "SETTINGS", s)
    return s


def test_final_check_refuses_without_flag(tmp_settings):
    with pytest.raises(SystemExit) as e:
        cli.main(["final-check"])
    assert "Refusing" in str(e.value.code)


def test_final_check_refuses_second_time(tmp_settings):
    Ledger(tmp_settings.ledger_path).append("final_check", {"holdout_start": "2025-01-01"})
    with pytest.raises(SystemExit) as e:
        cli.main(["final-check", "--i-understand-this-uses-the-holdout"])
    assert "already been run" in str(e.value.code)


def test_verify_ledger_exit_code(tmp_settings):
    Ledger(tmp_settings.ledger_path).append("note", {"text": "hello"})
    with pytest.raises(SystemExit) as e:
        cli.main(["verify-ledger"])
    assert e.value.code == 0
