"""Monthly investing (SIP) on real past prices, and a plain long-term mix for a beginner.

``simulate`` puts the same amount into the market index on the first trading day of every month (at that day's close,
after a 0.1% cost per buy) and reports what was put in, what it was worth at the last price, the yearly rate earned
(XIRR), the index's worst fall from a peak, and the lowest the pot ever stood against the money put in.

``past_ranges`` runs the same plan from every past start month for 3, 5 and 10 years and reports the worst, middle and
best results and the share of start months that ended below the money put in. These are past ranges only, never a
forecast: "In past years".

No look-ahead: every figure for a period uses only prices up to the end of that period, so adding later prices never
changes an earlier result (tests/test_sip.py checks this).

Indexes: India = NIFTYBEES (an exchange-traded fund on the Nifty 50; price only, payouts not counted). US and Brazil =
the engine's equal-weight index of the most-traded stocks (no fund matches it exactly; the US list holds only companies
still listed today, which flatters it).

Research only, not investment advice. Paper trading only.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd

NOTICE = "Research only, not investment advice. Paper trading only."
COST = 0.001                    # 0.1% per monthly buy
HORIZONS = (3, 5, 10)           # years, for the past ranges
PAST = "In past years"

MARKETS = {
    "nse_mirror": {"name": "India", "currency": "₹", "locale": "en-IN", "example": 5000.0,
                   "index": "the Nifty 50 index fund (NIFTYBEES)",
                   "note": "Prices only: payouts the fund made are not counted, so the real result was a little higher."},
    "world_us": {"name": "United States", "currency": "$", "locale": "en-US", "example": 100.0,
                 "index": "the engine's equal-weight index of the 500 most-traded US stocks",
                 "note": ("This index holds only companies still listed today, which makes the past look better than "
                          "it was. No cheap fund matches it exactly; a broad index fund is the nearest thing.")},
    "world_br": {"name": "Brazil (historical)", "currency": "R$", "locale": "en-US", "example": 500.0,
                 "index": "the engine's equal-weight index of the 150 most-traded Brazilian stocks",
                 "note": "Prices end in December 2020. Payouts are not counted.", "historical": True},
}


def load_index(market: str, data_dir: Path | str | None = None) -> pd.Series:
    """Daily closes of the market index (date-indexed, sorted, positive only)."""
    if data_dir is None:
        from ce.config import SETTINGS
        data_dir = SETTINGS.data_dir
    df = pd.read_parquet(Path(data_dir) / "clean" / market / "index.parquet", columns=["date", "close"])
    s = pd.Series(df["close"].to_numpy(float), index=pd.to_datetime(df["date"]), name="close").sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s[np.isfinite(s) & (s > 0)]


def xirr(dates, flows, lo: float = -0.9999, hi: float = 100.0) -> float | None:
    """Yearly rate r at which the flows (negative = money in, positive = money out) are worth zero today:
    sum(flow / (1 + r) ** (days / 365)). Bisection; None when there is no sign change."""
    d = pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[D]")
    f = np.asarray(flows, float)
    if len(f) < 2 or not (f.min() < 0 < f.max()):
        return None
    t = (d - d[0]).astype(float) / 365.0

    def npv(r):
        return float(np.sum(f / np.power(1.0 + r, t)))

    a, b = npv(lo), npv(hi)
    if a * b > 0:
        return None
    for _ in range(200):
        m = (lo + hi) / 2
        v = npv(m)
        if abs(v) < 1e-9 or hi - lo < 1e-12:
            break
        if (v > 0) == (a > 0):
            lo, a = m, v
        else:
            hi = m
    return (lo + hi) / 2


def monthly_buy_days(prices: pd.Series) -> pd.Series:
    """Close on the first trading day of each calendar month."""
    p = prices.sort_index()
    return p.groupby(p.index.to_period("M")).head(1)


def _drawdown(p: pd.Series) -> float | None:
    if len(p) < 2:
        return None
    return float((p / p.cummax() - 1).min())


def simulate(prices: pd.Series, monthly: float, start, end=None, cost: float = COST) -> dict:
    """Invest ``monthly`` on the first trading day of each month from ``start`` to ``end`` (default: the last price),
    valued at the last close on or before ``end``. Uses no price after ``end``."""
    p = prices.sort_index()
    if end is not None:
        p = p[p.index <= pd.Timestamp(end)]
    p = p[p.index >= pd.Timestamp(start)]
    buys = monthly_buy_days(p)
    if p.empty or buys.empty:
        return {"months": 0}
    units = monthly * (1 - cost) / buys
    held = units.cumsum().reindex(p.index, method="ffill").fillna(0.0)
    put = pd.Series(monthly * np.arange(1, len(buys) + 1), index=buys.index).reindex(p.index, method="ffill").fillna(0.0)
    pot = held * p
    value_now = float(pot.iloc[-1])
    invested = float(monthly * len(buys))
    flows = [-monthly] * len(buys) + [value_now]
    dates = list(buys.index) + [p.index[-1]]
    if dates[-1] == dates[-2]:          # last buy is today: fold it in
        flows = flows[:-2] + [value_now - monthly]
        dates = dates[:-1]
    rel = (pot / put.where(put > 0) - 1).dropna()
    return {"start": str(buys.index[0].date()), "end": str(p.index[-1].date()), "months": int(len(buys)),
            "invested": invested, "value": value_now, "gain": value_now - invested,
            "xirr": xirr(dates, flows), "index_max_drop": _drawdown(p),
            "worst_vs_put_in": float(rel.min()) if len(rel) else None, "cost": cost}


def windows(prices: pd.Series, years: int, monthly: float = 1.0, cost: float = COST) -> pd.DataFrame:
    """The plan run for exactly ``years`` * 12 monthly buys from every past start month, valued on the first trading
    day of the month after the last buy. Only windows that have ended inside the data are kept."""
    b = monthly_buy_days(prices)
    n = years * 12
    px, dt = b.to_numpy(float), list(b.index)
    rows = []
    for i in range(0, len(px) - n):
        units = monthly * (1 - cost) * np.sum(1.0 / px[i:i + n])
        value = units * px[i + n]
        r = xirr(dt[i:i + n + 1], [-monthly] * n + [value])
        rows.append({"start": dt[i], "end": dt[i + n], "multiple": value / (monthly * n), "xirr": r})
    return pd.DataFrame(rows, columns=["start", "end", "multiple", "xirr"])


def past_ranges(prices: pd.Series, horizons=HORIZONS, cost: float = COST) -> list[dict]:
    """Worst, middle and best yearly rate and money multiple over every past start month, per horizon, with the share
    of start months that ended below the money put in."""
    out = []
    for y in horizons:
        w = windows(prices, y, cost=cost)
        if w.empty:
            out.append({"years": y, "n": 0})
            continue
        x = w["xirr"].astype(float)
        out.append({"years": y, "n": int(len(w)), "first_start": str(w["start"].iloc[0].date()),
                    "last_start": str(w["start"].iloc[-1].date()),
                    "worst": float(x.min()), "middle": float(x.median()), "best": float(x.max()),
                    "worst_multiple": float(w["multiple"].min()), "middle_multiple": float(w["multiple"].median()),
                    "best_multiple": float(w["multiple"].max()),
                    "share_below": float((w["multiple"] < 1.0).mean())})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# A plain long-term mix by time horizon. General education, not advice: the same rough rule of thumb found in most
# beginner guides, with no product named.

LONG_TERM_MIX = [
    {"horizon": "Under 3 years", "safer": "80–100%", "index": "0–20%",
     "why": "Shares can fall a lot in a single year, and there may be no time to wait for a recovery."},
    {"horizon": "3 to 5 years", "safer": "50–70%", "index": "30–50%",
     "why": "Some time to ride out a fall, but not much."},
    {"horizon": "5 to 10 years", "safer": "30–50%", "index": "50–70%",
     "why": ("In past years in India and the US, 5+ years of monthly investing in the index rarely ended below the "
             "money put in; in Brazil about 1 in 8 five-year runs did.")},
    {"horizon": "Over 10 years", "safer": "20–30%", "index": "70–80%",
     "why": "Long enough that past falls were made up, though the future may differ."},
]
LONG_TERM_FIRST = ["Keep 3 to 6 months of spending in a savings account first, as an emergency fund.",
                   "Pay off expensive debt (credit cards, personal loans) before investing.",
                   "\"Safer savings\" means bank deposits or low-risk debt funds; \"broad index fund\" means a low-cost "
                   "fund that holds a whole market index, bought every month.",
                   "Never invest money you will need soon in shares."]
HONEST_NOTE = ("In this tool's own past tests, plain monthly investing in the market index has done better than its "
               "stock picks after costs. If you invest real money, a low-cost index fund bought every month is the "
               "plain choice most guides start with.")


def plan_payload(data_dir: Path | str | None = None, markets=None, examples: dict | None = None) -> dict:
    """Everything the page's "Monthly investing (SIP)" tab shows, from the index files on disk. Markets whose index
    file is missing are left out."""
    out = []
    for key in markets or MARKETS:
        meta = MARKETS.get(key, {"name": key, "currency": "", "locale": "en-US", "example": 100.0, "index": key,
                                 "note": ""})
        try:
            p = load_index(key, data_dir)
        except (FileNotFoundError, OSError, KeyError, ValueError):
            continue
        if len(p) < 300:
            continue
        amt = float((examples or {}).get(key, meta["example"]))
        start10 = (p.index[-1] - pd.DateOffset(years=10)).normalize()
        ex_start = start10 if start10 >= p.index[0] else p.index[0]
        out.append({"key": key, **meta, "example": amt, "prices_from": str(p.index[0].date()),
                    "prices_end": str(p.index[-1].date()), "sim": simulate(p, amt, ex_start),
                    "ranges": past_ranges(p)})
    return {"markets": out, "mix": LONG_TERM_MIX, "first": LONG_TERM_FIRST, "honest": HONEST_NOTE,
            "notice": NOTICE, "cost": COST, "built": str(_dt.date.today())}
