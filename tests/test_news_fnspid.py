import numpy as np
import pandas as pd

from ce.data.news_fnspid import add_news, clean_headlines, news_features


def _scored():
    return pd.DataFrame({"day": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-10", "2020-02-20"]),
                         "symbol": ["AAA", "AAA", "AAA", "AAA"], "score": [0.5, -0.1, 0.9, -0.8]})


def test_headline_never_used_on_or_before_its_labelled_date():
    rows = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]), "symbol": "AAA"})
    f = news_features(rows, _scored())
    assert np.isnan(f.loc[0, "nsent_30"]) and np.isnan(f.loc[0, "ncount_30"])
    assert np.isnan(f.loc[1, "nsent_30"])                       # same calendar day: not yet
    assert abs(f.loc[2, "nsent_30"] - 0.2) < 1e-12              # day after: mean of 0.5 and -0.1
    assert abs(f.loc[2, "ncount_30"] - np.log1p(2)) < 1e-12


def test_windows_and_zero_count_after_coverage_starts():
    rows = pd.DataFrame({"date": pd.to_datetime(["2020-01-12", "2020-02-15", "2020-03-01"]), "symbol": "AAA"})
    f = news_features(rows, _scored())
    assert abs(f.loc[0, "nsent_7"] - 0.9) < 1e-12               # only the 10 Jan one is within 7 days
    assert abs(f.loc[0, "nsent_30"] - (0.5 - 0.1 + 0.9) / 3) < 1e-12
    assert np.isnan(f.loc[1, "nsent_30"]) and f.loc[1, "ncount_30"] == 0.0   # nothing in 30 days, had coverage
    assert abs(f.loc[2, "nsent_30"] + 0.8) < 1e-12


def test_random_rows_only_see_strictly_earlier_headlines():
    rng = np.random.default_rng(1)
    days = pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 400, 300), "D")
    sc = pd.DataFrame({"day": days, "symbol": rng.choice(["A", "B"], 300), "score": rng.normal(size=300)})
    rows = pd.DataFrame({"date": pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 400, 200), "D"),
                         "symbol": rng.choice(["A", "B"], 200)})
    f = news_features(rows, sc)
    for i in range(0, 200, 17):
        d, s = rows.loc[i, "date"], rows.loc[i, "symbol"]
        h = sc[(sc.symbol == s) & (sc.day < d) & (sc.day >= d - pd.Timedelta(days=30))]
        exp = h.score.mean() if len(h) else np.nan
        assert (np.isnan(exp) and np.isnan(f.loc[i, "nsent_30"])) or abs(exp - f.loc[i, "nsent_30"]) < 1e-9


def test_clean_drops_roundups_and_keeps_first_duplicate():
    raw = pd.DataFrame({"Date": ["2020-01-02 10:00:00 UTC"] * 3 + ["2020-01-03 09:00:00 UTC", "2020-01-05 UTC"],
                        "Article_title": ["Stocks Moving", "Stocks Moving", "Stocks Moving", "AAA beats", "AAA beats"],
                        "Stock_symbol": ["AAA", "BBB", "CCC", "AAA", "AAA"]})
    c = clean_headlines(raw)
    assert list(c["title"]) == ["AAA beats"] and c["day"].iloc[0] == pd.Timestamp("2020-01-03")


def test_add_news_ranks_within_day():
    panel = pd.DataFrame({"date": pd.to_datetime(["2020-01-03", "2020-01-03"]), "symbol": ["AAA", "BBB"]})
    sc = pd.concat([_scored(), pd.DataFrame({"day": [pd.Timestamp("2020-01-02")], "symbol": ["BBB"], "score": [0.9]})])
    out = add_news(panel, sc)
    assert list(out["nsent_30_r"]) == [0.5, 1.0]
