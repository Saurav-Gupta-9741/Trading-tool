"""Loaders (hourly crypto, BIS policy rates) and no look-ahead in the intraday rules and the FX carry book."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from ce.backtest import intraday_fx as ix
from ce.data import crypto_hourly as ch
from ce.data import policy_rates as pr
from ce.data import world_crypto as wc


# ---------------------------------------------------------------- fixtures
def _hourly_bars(days=10, seed=0, symbols=("BTC", "ETH", "XRP"), start="2024-01-06"):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=24 * days, freq="h")
    rows = []
    for s in symbols:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(t))))
        open_ = np.concatenate([[100.0], close[:-1]])
        rows.append(pd.DataFrame({"time": t, "symbol": s, "open": open_, "high": np.maximum(open_, close),
                                  "low": np.minimum(open_, close), "close": close, "volume": 1.0}))
    return pd.concat(rows, ignore_index=True)


def _zip_rows(times, micro=False):
    ms = pd.DatetimeIndex(times).as_unit("ms").asi8.astype("int64")
    t = ms * 1000 if micro else ms
    df = pd.DataFrame({"a": t, "o": 1.0, "h": 1.1, "l": 0.9, "c": 1.05, "v": 5, "ct": t + 3_599_999, "qv": 5,
                       "n": 1, "tb": 1, "tq": 1, "i": 0})
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("x.csv", df.to_csv(index=False, header=False))
    return out.getvalue()


# ---------------------------------------------------------------- crypto loader
@pytest.mark.parametrize("micro", [False, True])
def test_hourly_frame_reads_ms_and_us(micro):
    times = pd.date_range("2025-03-01", periods=5, freq="h")
    f = ch.hourly_frame(wc.read_kline_zip(_zip_rows(times, micro)), "BTC")
    assert list(f["time"]) == list(times)
    assert (f["symbol"] == "BTC").all() and f["close"].iloc[0] == 1.05


def test_read_symbol_and_load(tmp_path):
    d = tmp_path / "BTCUSDT"
    d.mkdir()
    (d / "BTCUSDT-1h-2024-12.zip").write_bytes(_zip_rows(pd.date_range("2024-12-31", periods=24, freq="h")))
    (d / "BTCUSDT-1h-2025-01.zip").write_bytes(_zip_rows(pd.date_range("2025-01-01", periods=24, freq="h"), True))
    bars = ch.load(tmp_path, coins=["BTC", "ETH"])
    assert len(bars) == 48 and bars["time"].is_monotonic_increasing
    with pytest.raises(FileNotFoundError):
        ch.load(tmp_path / "none", coins=["BTC"])


def test_day_table_values_and_incomplete_days_dropped():
    bars = _hourly_bars(days=3, symbols=("BTC",))
    drop = bars.index[(bars["time"] >= "2024-01-07 05:00") & (bars["time"] < "2024-01-07 06:00")]
    days = ch.day_table(bars.drop(drop))
    assert list(days["day"].dt.strftime("%m-%d")) == ["01-06", "01-08"]
    b = bars.set_index("time")
    r = days.iloc[0]
    assert r["o0"] == b.loc["2024-01-06 00:00", "open"]
    assert r["o12"] == b.loc["2024-01-06 12:00", "open"]
    assert r["c24"] == b.loc["2024-01-06 23:00", "close"]


# ---------------------------------------------------------------- crypto rules: no look-ahead
def test_rule_a_signal_ignores_afternoon_and_later_days():
    bars = _hourly_bars(days=8)
    days = ch.day_table(bars)
    base = ix.rule_a_trades(days)
    # change every price after the 12:00 entry on day 3 (the 12:00 bar's open is the entry price, known then):
    # sides on day 3 must not move; earlier days' results unchanged
    cut = pd.Timestamp("2024-01-08 12:00")
    b2 = bars.copy()
    rng = np.random.default_rng(9)
    m_open, m_close = b2["time"] > cut, b2["time"] >= cut
    b2.loc[m_open, "open"] *= np.exp(rng.normal(0, 0.2, m_open.sum()))
    b2.loc[m_close, "close"] *= np.exp(rng.normal(0, 0.2, m_close.sum()))
    alt = ix.rule_a_trades(ch.day_table(b2))
    key = ["symbol", "day"]
    j = base.merge(alt, on=key, suffixes=("", "_alt"))
    assert (j.loc[j["day"] <= "2024-01-08", "side"] == j.loc[j["day"] <= "2024-01-08", "side_alt"]).all()
    early = j["day"] < "2024-01-08"
    assert np.allclose(j.loc[early, "ret"], j.loc[early, "ret_alt"])


def test_rule_a_arithmetic():
    days = pd.DataFrame({"symbol": ["X", "X"], "day": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                         "o0": [100.0, 100.0], "o12": [110.0, 90.0], "c24": [121.0, 99.0]})
    tr = ix.rule_a_trades(days, cost=0.0025)
    assert list(tr["side"]) == [1.0, -1.0]
    assert np.allclose(tr["gross"], [0.10, -0.10]) and np.allclose(tr["ret"], [0.0975, -0.1025])


def test_rule_b_uses_weekend_only_and_trades_monday():
    bars = _hourly_bars(days=14, start="2024-01-06")  # starts on a Saturday
    days = ch.day_table(bars)
    tr = ix.rule_b_trades(days)
    assert (tr["day"].dt.day_of_week == 0).all() and len(tr) == 2 * 3
    b2 = bars.copy()
    mon = b2["time"].dt.day_of_week == 0
    b2.loc[mon & (b2["time"].dt.hour > 0), ["open", "close"]] *= 1.5  # Monday after 00:00
    alt = ix.rule_b_trades(ch.day_table(b2))
    assert (tr["side"].to_numpy() == alt["side"].to_numpy()).all()
    # side is the opposite of the weekend move
    d = days.set_index(["symbol", "day"])
    r0 = tr.iloc[0]
    wk = d.loc[(r0["symbol"], r0["day"]), "o0"] / d.loc[(r0["symbol"], r0["day"] - pd.Timedelta(days=2)), "o0"] - 1
    assert r0["side"] == -np.sign(wk)


def test_per_day_weights_and_stats():
    days = pd.DataFrame({"symbol": ["A", "B"], "day": pd.to_datetime(["2024-01-01"] * 2),
                         "o0": 1.0, "o12": 1.0, "c24": 1.0})
    tr = pd.DataFrame({"symbol": ["A"], "day": pd.to_datetime(["2024-01-01"]), "ret": [0.02]})
    assert ix._per_day(tr, days).iloc[0] == pytest.approx(0.01)
    assert ix.max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(-0.5)
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 2000)
    y = 0.5 + 2 * x + rng.normal(0, 1, 2000)
    a = ix.alpha_t(y, x)
    assert a["beta"] == pytest.approx(2, abs=0.1) and a["t"] > 10
    assert abs(ix.nw_t(rng.normal(0, 1, 5000))) < 4


# ---------------------------------------------------------------- policy rates loader
def _rates_csv(tmp_path):
    p = tmp_path / "daily.csv"
    p.write_text("date,country_code,country,rate\n"
                 "2024-01-01,US,United States,5.0\n2024-01-01,JP,Japan,-0.1\n2024-01-01,XM,Euro area,4.0\n"
                 "2024-01-05,US,United States,5.5\n2024-01-03,XM,Euro area,bad\n2024-01-01,BR,Brazil,11.0\n")
    return p


def test_policy_rates_read_wide_known(tmp_path):
    long = pr.read_daily(_rates_csv(tmp_path))
    assert set(long["currency"]) == {"USD", "JPY", "EUR"}           # Brazil not in G10; bad row dropped
    w = pr.rates_wide(long, end="2024-01-08")
    assert w.loc["2024-01-04", "USD"] == 5.0 and w.loc["2024-01-05", "USD"] == 5.5
    assert w.loc["2024-01-08", "JPY"] == -0.1                          # forward-filled
    k = pr.rates_known(w)
    assert k.loc["2024-01-05", "USD"] == 5.0 and k.loc["2024-01-06", "USD"] == 5.5  # used from the next day
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        pr.read_daily(bad)


# ---------------------------------------------------------------- FX carry
def _fx(n=600, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    cur = ["EUR", "JPY", "GBP", "CHF", "AUD", "NZD", "CAD", "SEK", "NOK"]
    spot = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.005, (n, len(cur))), 0)), index=idx, columns=cur)
    cal = pd.date_range(idx[0] - pd.Timedelta(days=5), idx[-1], freq="D")
    base = {"USD": 2.0, "EUR": 1.0, "JPY": 0.0, "GBP": 3.0, "CHF": 0.5, "AUD": 4.0, "NZD": 5.0, "CAD": 2.5,
            "SEK": 1.5, "NOK": 3.5}
    rates = pd.DataFrame({k: v for k, v in base.items()}, index=cal)
    return spot, rates


def test_excess_returns_adds_interest_by_calendar_days():
    spot, rates = _fx(10)
    xi = ix.excess_returns(spot, rates)
    xs = ix.excess_returns(spot, rates, with_interest=False)
    i = spot.index
    monday = next(k for k in range(1, len(i)) if i[k].day_of_week == 0)
    gap = (i[monday] - i[monday - 1]).days
    assert gap == 3
    assert xi["NZD"].iloc[monday - 1] - xs["NZD"].iloc[monday - 1] == pytest.approx(0.03 * 3 / 365)
    assert (xi["USD"] == 0).all()


def test_carry_ranks_on_known_rates_only():
    spot, rates = _fx(300)
    dec = ix.month_end_rows(spot.index[1:])
    d = dec[3]
    known = pr.rates_known(rates)
    t0 = ix.carry_targets(known, [d], list(spot.columns) + ["USD"]).iloc[0]
    assert t0["NZD"] > 0 and t0["AUD"] > 0 and t0["NOK"] > 0 and t0["JPY"] < 0 and t0["CHF"] < 0
    r2 = rates.copy()
    r2.loc[d:, "JPY"] = 9.0       # a change dated ON the decision day must not be seen
    t1 = ix.carry_targets(pr.rates_known(r2), [d], list(spot.columns) + ["USD"]).iloc[0]
    assert (t0 == t1).all()
    t2 = ix.carry_targets(pr.rates_known(r2), [d + pd.Timedelta(days=1)], list(spot.columns) + ["USD"]).iloc[0]
    assert t2["JPY"] > 0          # ... but is seen the day after


def test_momentum_targets_ignore_the_future_and_book_lags_two_rows():
    spot, rates = _fx(600)
    xi = ix.excess_returns(spot, rates)
    dec = ix.month_end_rows(xi.index)
    d = dec[14]
    t0 = ix.momentum_targets(xi, [d])
    x2 = xi.copy()
    x2.loc[x2.index > d] *= -3
    assert (ix.momentum_targets(x2, [d]) == t0).all().all()
    tg = pd.DataFrame([{"NZD": 1.0, "JPY": -1.0}], index=[d]).reindex(columns=xi.columns).fillna(0.0)
    r, turn = ix.book_returns(xi, tg, cost_rt=0.0)
    i = xi.index.get_loc(d)
    assert r.iloc[i + 1] == 0.0                                    # traded at the next close: no return yet
    assert r.iloc[i + 2] == pytest.approx(xi["NZD"].iloc[i + 2] - xi["JPY"].iloc[i + 2])
    assert turn.iloc[i + 2] == pytest.approx(2.0)
    rc, _ = ix.book_returns(xi, tg, cost_rt=0.0005)
    assert r.iloc[i + 2] - rc.iloc[i + 2] == pytest.approx(2.0 * 0.00025)


def test_rank_weights_ties_and_size():
    w = ix.rank_weights(pd.Series({"B": 1.0, "A": 1.0, "C": 2.0, "D": 0.0, "E": 3.0, "F": -1.0}))
    assert w.sum() == pytest.approx(0) and (w != 0).sum() == 6
    assert (ix.rank_weights(pd.Series({"A": 1.0, "B": 2.0})) == 0).all()
