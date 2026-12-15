"""The committed sector map is well formed and is what the data layer reads."""
import pandas as pd

from ce.data import store
from ce.data.download import SECTOR_TICKERS

ALLOWED = set(SECTOR_TICKERS) | {"CAPITAL_GOODS", "CEMENT", "CHEMICALS", "CONSUMER", "HEALTHCARE", "SERVICES", "TELECOM"}


def test_sector_map_file():
    m = pd.read_csv(store.CONFIG_DIR / "nifty100_sectors.csv")
    assert list(m.columns) == ["symbol", "sector", "group"]
    assert m["symbol"].is_unique
    assert (m["group"] == "NIFTY50").sum() == 50 and (m["group"] == "NEXT50").sum() == 50
    assert set(m["sector"]) <= ALLOWED, set(m["sector"]) - ALLOWED
    assert m["symbol"].str.fullmatch(r"[A-Z0-9&\-]+").all()


def test_sector_map_lookup_and_fallback_list(tmp_path, monkeypatch):
    out = store.sector_map(["HDFCBANK", "TCS", "NOT_A_STOCK"])
    assert out.set_index("symbol")["sector"].to_dict() == {"HDFCBANK": "BANK", "TCS": "IT", "NOT_A_STOCK": "UNKNOWN"}
    fb = store.fallback_symbols()
    assert len(fb) == 100 and "HDFC" not in fb  # former constituents are not in today's fallback list
