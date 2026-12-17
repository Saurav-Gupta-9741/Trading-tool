import pandas as pd
import pytest

from ce.export.tradingview import _ms, export, pine_script, signals_frame


def _rows():
    return pd.DataFrame({"symbol": ["RELIANCE", "RELIANCE", "TCS"], "date": pd.to_datetime(["2021-03-10", "2021-03-11", "2021-03-10"]),
                         "level": ["HIGH", "NO TRADE", "LOW"], "entry": [100.0, 101.0, 50.0], "atr": [2.0, 2.0, 1.0],
                         "prob": [0.38, 0.3, 0.2]})


def test_levels_and_filtering():
    s = signals_frame(_rows())
    assert list(s["level"]) == ["HIGH", "LOW"]
    r = s.iloc[0]
    assert r["stop"] == 98.0 and r["target"] == 104.0 and r["entry_date"] == pd.Timestamp("2021-03-11")


def test_bar_time_is_0915_ist():
    assert _ms(pd.Timestamp("2021-03-11")) == int(pd.Timestamp("2021-03-11 03:45", tz="UTC").value // 1_000_000)


def test_pine_holds_only_that_symbol(tmp_path):
    out = export(_rows(), "RELIANCE", tmp_path)
    txt = open(out["pine"]).read()
    assert out["signals"] == 1 and txt.startswith("//@version=5") and "104.00" in txt and "50.00" not in txt
    assert "Research only" in txt
    with pytest.raises(ValueError):
        pine_script(signals_frame(_rows()), "INFY")
