"""Round-3 quant review: the information end of a stopped stock's last rows.

A stock that stopped trading is only known to have ended once the market has traded a full horizon past its last
bar. Its tail rows (window cut short by the end) are labelled with the last close, but that label is knowable only
then, so their ``label_end`` (used by the purge, the research mask and every "resolved before" filter) must not be
earlier than that day. Before the fix it was the stock's last bar, so a fold starting a few days after a delisting
trained on outcomes it could not yet know.
"""
import numpy as np
import pandas as pd

from ce.labels.triple_barrier import label_panel

DAYS = pd.bdate_range("2024-01-01", periods=100)
H = 5


def _bars(sym, days, price, rng=0.01):
 return pd.DataFrame({"date": days, "symbol": sym, "open": price, "high": price * (1 + rng),
                      "low": price * (1 - rng), "close": price})


def _feats(prices, atr=0.1):
 return prices[["symbol", "date"]].assign(atr=atr)


def test_ended_stock_tail_rows_end_when_the_end_is_known():
 dead = _bars("DEAD", DAYS[:31], 100.0)          # last bar DAYS[30]
 alive = _bars("ALIVE", DAYS, 50.0)
 p = pd.concat([dead, alive], ignore_index=True)
 lab = label_panel(p, _feats(p), H, 2.0, 1.0, 0.004)
 d = lab[lab["symbol"] == "DEAD"].set_index("date")
 known = DAYS[30 + H + 1]                         # the first day the backtest itself would call DEAD ended
 tail = d.loc[DAYS[26]:DAYS[29]]                  # rows whose 5-day window runs past the last bar
 assert len(tail) == 4 and tail["label"].notna().all()
 assert (tail["label_end"] >= known).all()
 # a row with its full window inside the stock's bars keeps its own end
 assert d.loc[DAYS[25], "label_end"] == DAYS[30]
 # so a block starting after the last bar but before the end is known does not train on them
 ts = DAYS[33]
 assert not ((lab["symbol"] == "DEAD") & (lab["label_end"] < ts) & (lab["date"] >= DAYS[26])).any()


def test_frog_in_the_pan_uses_only_the_12_1_window():
    from ce.features.factors import price_factors

    rng = np.random.default_rng(0)
    n = 320
    days = pd.bdate_range("2020-01-01", periods=n)
    steps = np.r_[np.full(160, 0.001), rng.normal(0, 0.02, n - 160)]
    p = pd.DataFrame({"symbol": "A", "date": days, "close": 100 * np.exp(np.cumsum(steps))})
    f = price_factors(p).set_index("date")["id_12_1"]
    t = 300
    # changing every bar after t-21 leaves the value at t unchanged (it reads returns up to bar t-21 only)
    q = p.copy()
    q.loc[t - 20:, "close"] *= np.exp(rng.normal(0, 0.05, n - (t - 20)))
    assert np.isclose(price_factors(q).set_index("date")["id_12_1"].iloc[t], f.iloc[t])
    # by hand: returns of bars t-251+1 .. t-21
    r = np.diff(np.log(p["close"].to_numpy()))[t - 252: t - 21]
    want = np.sign(r.sum()) * ((r < 0).mean() - (r > 0).mean())
    assert np.isclose(f.iloc[t], want)
    assert f.iloc[:252].isna().all() or f.iloc[:200].isna().all()
