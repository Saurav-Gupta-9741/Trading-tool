"""SEC fundamentals: a filed value is never visible on or before its filing date, restatements count from their own
filing, and market value uses the public float rescaled by the adjusted price."""
import numpy as np
import pandas as pd
import pytest

from ce.data.sec_fundamentals import facts_frame, point_in_time, snapshots
from ce.models.monthly_rank import FUND, X_COLS, X_COLS_FUND, add_fundamentals


def _f(val, end, filed, form="10-K", start=None):
    d = {"val": val, "end": end, "filed": filed, "form": form}
    if start:
        d["start"] = start
    return d


def _cf():
    usd = lambda *rows: {"units": {"USD": list(rows)}}  # noqa: E731
    return {"facts": {
        "us-gaap": {
            "StockholdersEquity": usd(_f(400.0, "2019-12-31", "2020-03-02"),
                                      _f(300.0, "2018-12-31", "2019-03-01"),
                                      _f(410.0, "2020-03-31", "2020-05-01", "10-Q"),
                                      _f(999.0, "2019-12-31", "2020-02-20", "8-K")),  # not a 10-K/10-Q: ignored
            "Assets": usd(_f(1000.0, "2019-12-31", "2020-03-02"), _f(800.0, "2018-12-31", "2020-03-02")),
            "NetIncomeLoss": usd(_f(50.0, "2019-12-31", "2020-03-02", start="2019-01-01"),
                                 _f(60.0, "2019-12-31", "2020-06-15", "10-K/A", start="2019-01-01"),
                                 _f(10.0, "2020-03-31", "2020-05-01", "10-Q", start="2020-01-01")),
            "Revenues": usd(_f(500.0, "2019-12-31", "2020-03-02", start="2019-01-01")),
            "CostOfRevenue": usd(_f(300.0, "2019-12-31", "2020-03-02", start="2019-01-01")),
            "NetCashProvidedByUsedInOperatingActivities": usd(_f(80.0, "2019-12-31", "2020-03-02",
                                                                 start="2019-01-01")),
        },
        "dei": {"EntityPublicFloat": usd(_f(2000.0, "2019-06-28", "2020-03-02"))},
    }}


def _prices():
    d = pd.bdate_range("2019-06-03", "2020-07-31")
    return pd.DataFrame({"symbol": "X", "date": d, "close": np.where(d <= "2019-06-28", 10.0, 20.0)})


def _pit(dates):
    snaps = snapshots(facts_frame(_cf(), "X"))
    rows = pd.DataFrame({"date": pd.to_datetime(dates), "symbol": "X"})
    return point_in_time(rows, snaps, _prices()).set_index("date")


def test_not_visible_on_or_before_filing_date():
    f = _pit(["2020-02-28", "2020-03-02", "2020-03-03"])
    assert f.loc["2020-02-28", FUND].isna().all()          # only the 2018 book is filed; no float yet -> no mv
    assert f.loc["2020-03-02", FUND].isna().all()          # filing day itself: not yet usable
    r = f.loc["2020-03-03"]
    mv = 2000.0 * 20.0 / 10.0                              # float rescaled by adjusted close since the float date
    assert r["mv"] == pytest.approx(mv)
    assert r["bm"] == pytest.approx(400.0 / mv)
    assert r["ep"] == pytest.approx(50.0 / mv)
    assert r["gpa"] == pytest.approx(200.0 / 1000.0)
    assert r["ag"] == pytest.approx(1000.0 / 800.0 - 1)
    assert r["acc"] == pytest.approx((50.0 - 80.0) / 900.0)


def test_later_quarter_and_restatement_count_from_their_own_filing():
    f = _pit(["2020-05-01", "2020-05-04", "2020-06-15", "2020-06-16"])
    mv = 4000.0
    assert f.loc["2020-05-01", "bm"] == pytest.approx(400.0 / mv)  # 10-Q filed that day: not yet
    assert f.loc["2020-05-04", "bm"] == pytest.approx(410.0 / mv)
    assert f.loc["2020-06-15", "ep"] == pytest.approx(50.0 / mv)   # 10-K/A filed that day: not yet
    assert f.loc["2020-06-16", "ep"] == pytest.approx(60.0 / mv)


def test_never_uses_a_value_filed_after_the_row_date_on_random_dates():
    facts = facts_frame(_cf(), "X")
    snaps = snapshots(facts)
    rows = pd.DataFrame({"date": _prices()["date"], "symbol": "X"})
    m = pd.merge_asof(rows, snaps.sort_values("filed"), left_on="date", right_on="filed", by="symbol",
                      allow_exact_matches=False)
    assert (m["filed"].dropna() < m.loc[m["filed"].notna(), "date"]).all()
    # each snapshot is built only from facts filed on or before its own date
    for _, s in snaps.iterrows():
        used = facts[facts["filed"] <= s["filed"]]
        assert s["be_end"] == used[(used["item"] == "equity")]["end"].max()


def test_add_fundamentals_ranks_within_date():
    p = _prices().assign(symbol="X")
    q = p.assign(symbol="Y")
    panel = pd.DataFrame({"date": pd.to_datetime(["2020-03-03"] * 2), "symbol": ["X", "Y"]})
    snaps = pd.concat([snapshots(facts_frame(_cf(), "X")), snapshots(facts_frame(_cf(), "Y"))])
    out = add_fundamentals(panel, snaps, pd.concat([p, q]))
    assert out["bm_r"].tolist() == [0.75, 0.75]            # tie -> average percentile
    assert X_COLS_FUND[: len(X_COLS)] == X_COLS and len(X_COLS_FUND) == len(X_COLS) + 5
