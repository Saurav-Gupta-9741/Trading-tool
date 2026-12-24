"""Loaders for crypto (Binance bulk klines) and FX (ECB rates via Frankfurter), on small hand-made fixtures."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from ce.data import world_crypto as wc
from ce.data import world_fx as wf


# ---------------------------------------------------------------- crypto
def _kline_zip(days, start_px, seed, micro=False, header=False, vol=1000.0):
    rng = np.random.default_rng(seed)
    close = start_px * np.exp(np.cumsum(rng.normal(0, 0.03, len(days))))
    open_ = np.concatenate([[start_px], close[:-1]])
    t = pd.DatetimeIndex(days).as_unit("ms").asi8.astype("int64")  # ms
    if micro:
        t = t * 1000
    df = pd.DataFrame({"a": t, "o": open_, "h": np.maximum(open_, close) * 1.02, "l": np.minimum(open_, close) * 0.98,
                       "c": close, "v": vol, "ct": t + 86_399_999, "qv": vol * close, "n": 10, "tb": 1, "tq": 1,
                       "i": 0})
    buf = io.StringIO()
    if header:
        buf.write(",".join(wc.KLINE_COLS) + "\n")
    df.to_csv(buf, index=False, header=False)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("x.csv", buf.getvalue())
    return out.getvalue(), close


def _write_symbol(root, sym, days, start_px, seed, vol=1000.0):
    d = root / sym
    d.mkdir(parents=True, exist_ok=True)
    s = pd.Series(days)
    for i, (m, g) in enumerate(s.groupby(s.dt.to_period("M"))):
        blob, _ = _kline_zip(pd.DatetimeIndex(g), start_px * (1 + 0.01 * i), seed + i, micro=m.year >= 2025,
                             header=(i == 1), vol=vol)
        (d / f"{sym}-1d-{m}.zip").write_bytes(blob)


def test_kline_ms_and_micro_and_header():
    days = pd.date_range("2024-12-30", periods=5, freq="D")
    for micro, header in ((False, False), (True, True)):
        blob, close = _kline_zip(days, 10.0, 1, micro=micro, header=header)
        f = wc.kline_frame(wc.read_kline_zip(blob), "XUSDT")
        assert list(f["Date"]) == list(days)
        assert np.allclose(f["Close"].astype(float), close)


def test_weekdays_only_keeps_monday_open_gap():
    days = pd.date_range("2024-01-01", periods=14, freq="D")  # Mon 1 Jan .. Sun 14 Jan
    blob, close = _kline_zip(days, 10.0, 2)
    df, _ = wc.world.clean_price_frame(wc.kline_frame(wc.read_kline_zip(blob), "X"), "X")
    w = wc.weekdays_only(df)
    assert len(w) == 10 and (w["date"].dt.day_of_week < 5).all()
    fri, mon = w[w["date"] == "2024-01-05"].iloc[0], w[w["date"] == "2024-01-08"].iloc[0]
    # Monday's open = Sunday's close: the weekend move sits in the Friday-close -> Monday-open gap, not lost
    assert np.isclose(mon["open"], close[6]) and np.isclose(fri["close"], close[4])


def test_candidates_exclude_stables_and_leveraged():
    syms = wc.candidate_symbols(["BTC", "USDC", "BTCUP", "ETHDOWN", "FDUSD", "LUNA", "BTC"])
    assert syms == ["BTCUSDT", "LUNAUSDT"]
    assert all(s.endswith("USDT") for s in wc.candidate_symbols())
    assert wc.kline_url("BTCUSDT", "2024-01").endswith("/BTCUSDT/1d/BTCUSDT-1d-2024-01.zip")


def test_build_crypto_keeps_delisted(tmp_path):
    days = pd.date_range("2022-01-01", "2023-12-31", freq="D")
    _write_symbol(tmp_path, "AAAUSDT", days, 100, 10, vol=5000)
    _write_symbol(tmp_path, "BBBUSDT", days, 5, 20, vol=90000)
    _write_symbol(tmp_path, "DEADUSDT", days[:400], 50, 30, vol=8000)  # delisted after ~13 months
    _write_symbol(tmp_path, "USDCUSDT", days, 1, 40, vol=1e9)  # stablecoin: never a candidate
    d = wc.build(tmp_path, start="2022-01-01", top=10, min_days=200)
    info = d["_info"]
    assert set(d["prices"]["symbol"]) == {"AAA", "BBB", "DEAD"}
    assert info["candidates_in_archive"] == 3 and info["candidates_ended_early"] == 1
    assert info["ended_early_in_pool"] == ["DEAD"]
    assert (pd.to_datetime(d["prices"]["date"]).dt.day_of_week < 5).all()
    assert "delisted pairs kept" in d["source"]["source"].iat[0]
    assert json.loads(d["source"]["checks"].iat[0])["candidates_ended_early"] == 1


def test_crypto_split_gaps():
    d = list(pd.bdate_range("2022-10-03", periods=20)) + list(pd.bdate_range("2023-09-01", periods=5))
    df = pd.DataFrame({"date": d, "symbol": "FTT", "close": 1.0})
    segs = wc.split_gaps(df)
    assert [s["symbol"].iat[0] for s in segs] == ["FTT", "FTT-2"] and [len(s) for s in segs] == [20, 5]
    assert wc.split_gaps(df.iloc[:0]) == []


# ---------------------------------------------------------------- FX
def _fx_json(path, start, end, rates: dict, base="USD", skip=None):
    days = pd.bdate_range(start, end)
    out = {}
    for i, dday in enumerate(days):
        out[str(dday.date())] = {c: v * (1 + 0.001 * np.sin(i + k)) for k, (c, v) in enumerate(rates.items())
                                 if not (skip and c in skip and skip[c][0] <= dday <= skip[c][1])}
    path.write_text(json.dumps({"amount": 1.0, "base": base, "start_date": start, "end_date": end, "rates": out}))
    return path


def test_read_rates_and_base_check(tmp_path):
    p = _fx_json(tmp_path / "usd_2020.json", "2020-01-01", "2020-01-31", {"EUR": 0.9, "JPY": 110.0, "USD": 1.0})
    r = wf.read_rates([p])
    assert set(r["currency"]) == {"EUR", "JPY"}
    bad = _fx_json(tmp_path / "eur.json", "2020-01-01", "2020-01-10", {"USD": 1.1}, base="EUR")
    with pytest.raises(ValueError):
        wf.read_rates([bad])


def test_currency_frame_ohlc_rules():
    g = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=4), "rate": [2.0, 4.0, 1.0, 2.0]})
    f = wf.currency_frame(g)
    assert np.allclose(f["Close"], [0.5, 0.25, 1.0, 0.5])  # USD per unit = 1 / units per USD
    assert np.allclose(f["Open"], f["Close"])  # same-day close: a next-open fill is the next day's close
    assert np.allclose(f["High"], [0.5, 0.5, 1.0, 1.0]) and np.allclose(f["Low"], [0.5, 0.25, 0.25, 0.5])
    assert np.allclose(f["Close"] * f["Volume"], wf.FLAT_TRADED_VALUE)


def test_split_gaps():
    d = list(pd.bdate_range("2008-01-01", periods=5)) + list(pd.bdate_range("2018-01-01", periods=3))
    segs = wf.split_gaps(pd.DataFrame({"date": d, "rate": 1.0}), "ISK")
    assert [n for n, _ in segs] == ["ISK", "ISK-2"] and [len(s) for _, s in segs] == [5, 3]


def test_build_fx(tmp_path):
    rates = {"EUR": 0.9, "JPY": 110.0, "GBP": 0.8, "OLD": 5.0, "ISK": 120.0}
    _fx_json(tmp_path / "usd_2020.json", "2020-01-01", "2020-12-31", rates,
             skip={"ISK": (pd.Timestamp("2020-05-01"), pd.Timestamp("2020-06-30"))})
    _fx_json(tmp_path / "usd_2021.json", "2021-01-01", "2021-12-31", {k: v for k, v in rates.items() if k != "OLD"})
    d = wf.build(tmp_path, start="2020-01-01", min_days=60)
    info = d["_info"]
    assert set(d["prices"]["symbol"]) == {"EUR", "JPY", "GBP", "OLD", "ISK", "ISK-2"}
    assert info["ended_in_pool"] == ["ISK", "OLD"]  # ISK's first segment ends at the pause
    p = d["prices"]
    assert np.allclose(p["open"], p["close"]) and (p["high"] >= p["close"]).all()
    eur = p[p["symbol"] == "EUR"]
    assert np.isclose(eur["close"].iat[0], 1 / 0.9, rtol=0.01)
    assert "not tradeable quotes" in d["source"]["source"].iat[0]


def test_daily_kline_zips_only_for_months_not_archived(tmp_path):
    from ce.data.world_crypto import _kline_files

    for n in ("BTCUSDT-1d-2026-11.zip", "BTCUSDT-1d-2026-11-30.zip", "BTCUSDT-1d-2026-12-01.zip",
              "BTCUSDT-1d-2026-12-02.zip"):
        (tmp_path / n).write_bytes(b"")
    names = [p.name for p in _kline_files(tmp_path)]
    assert names == ["BTCUSDT-1d-2026-11.zip", "BTCUSDT-1d-2026-12-01.zip", "BTCUSDT-1d-2026-12-02.zip"]
