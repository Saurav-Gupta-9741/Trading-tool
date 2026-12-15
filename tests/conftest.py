import pandas as pd
import pytest

from ce.data.store import build_synthetic


@pytest.fixture(scope="session")
def small_market():
    return build_synthetic("planted", n_stocks=25, seed=3, start="2014-01-01", end="2019-12-31")


def one_symbol(n=60, start=100.0):
    d = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"date": d, "open": start, "high": start + 0.5, "low": start - 0.5, "close": start})
