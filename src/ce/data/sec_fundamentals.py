"""US company fundamentals from SEC EDGAR XBRL ``companyfacts``, strictly point in time. Research only, paper only.

A filed fact is usable only on trading days strictly AFTER its ``filed`` date (never from its period end). At each
filing event the state is rebuilt from every fact filed on or before it: for each item the latest period end, and for
that period the best concept (priority list) and then the latest filing (so a restatement counts from its own filing
date only). Panel rows take the last event strictly before their date (``merge_asof`` without exact matches).

Factors (classic, published; see reports/sec_fund_plan.md):

* ``bm``  book-to-market (Fama and French 1992): latest stockholders' equity / market value (negative book -> NaN).
* ``ep``  earnings yield (Basu 1977): latest annual net income / market value.
* ``gpa`` gross profitability (Novy-Marx 2013): annual (revenue - cost of revenue, or GrossProfit) / total assets
  at that fiscal year end.
* ``ag``  asset growth (Cooper, Gulen and Schill 2008): total assets / prior fiscal year's - 1.
* ``acc`` accruals (Sloan 1996): (net income - operating cash flow) / average total assets of the two year ends.

Market value: price files are split- and dividend-adjusted, so shares x price breaks across splits. Instead
market value at t = latest filed ``dei:EntityPublicFloat`` (dollars as of the float date) x adjusted close(t) /
adjusted close(float date); both closes are known at t.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "10-KT", "10-KT/A", "10-QT", "10-QT/A"}
CONCEPTS: dict[str, list[tuple[str, str]]] = {
    "equity": [("us-gaap", "StockholdersEquity"),
               ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")],
    "assets": [("us-gaap", "Assets")],
    "ni": [("us-gaap", "NetIncomeLoss"), ("us-gaap", "ProfitLoss")],
    "gp": [("us-gaap", "GrossProfit")],
    "rev": [("us-gaap", "Revenues"), ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
            ("us-gaap", "SalesRevenueNet"), ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
            ("us-gaap", "SalesRevenueGoodsNet")],
    "cogs": [("us-gaap", "CostOfRevenue"), ("us-gaap", "CostOfGoodsAndServicesSold"), ("us-gaap", "CostOfGoodsSold"),
             ("us-gaap", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization")],
    "cfo": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
            ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")],
    "float": [("dei", "EntityPublicFloat")],
}
ANNUAL_DAYS = (340, 390)
FACTORS = ["bm", "ep", "gpa", "ag", "acc"]
MAX_AGE_DAYS = 548          # a fact whose period ended more than ~18 months before the day is stale
MAX_FLOAT_AGE_DAYS = 730    # the float date is mid-year and only refreshed by the next 10-K


def facts_frame(cf: dict, symbol: str) -> pd.DataFrame:
    """Long frame (symbol, item, prio, start, end, val, filed, form, days) of the USD facts this module uses."""
    rows = []
    facts = cf.get("facts", {})
    for item, concepts in CONCEPTS.items():
        for prio, (tax, name) in enumerate(concepts):
            units = facts.get(tax, {}).get(name, {}).get("units", {})
            for f in units.get("USD", []):
                if f.get("form") not in FORMS or f.get("val") is None or not f.get("filed") or not f.get("end"):
                    continue
                rows.append((symbol, item, prio, f.get("start"), f["end"], float(f["val"]), f["filed"], f["form"]))
    df = pd.DataFrame(rows, columns=["symbol", "item", "prio", "start", "end", "val", "filed", "form"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    df["days"] = (df["end"] - df["start"]).dt.days
    return df


def load_facts(cf_dir: str | Path, mapping: pd.DataFrame) -> pd.DataFrame:
    """Facts of every (symbol, cik) row of ``mapping`` whose companyfacts JSON exists in ``cf_dir``."""
    out = []
    for sym, cik in zip(mapping["symbol"], mapping["cik"].astype(str).str.zfill(10)):
        p = Path(cf_dir) / f"CIK{cik}.json"
        if p.exists():
            out.append(facts_frame(json.loads(p.read_text()), sym))
    return pd.concat(out, ignore_index=True) if out else facts_frame({}, "")


def _pick(rows: pd.DataFrame) -> tuple[float, pd.Timestamp]:
    """Best row of one period: lowest concept priority, then the latest filing."""
    r = rows.sort_values(["prio", "filed"], ascending=[True, False]).iloc[0]
    return float(r["val"]), r["end"]


def _latest(rows: pd.DataFrame) -> tuple[float, pd.Timestamp]:
    if rows.empty:
        return np.nan, pd.NaT
    return _pick(rows[rows["end"] == rows["end"].max()])


def _at(rows: pd.DataFrame, end: pd.Timestamp, tol: int) -> float:
    if rows.empty or pd.isna(end):
        return np.nan
    r = rows[(rows["end"] - end).abs().dt.days <= tol]
    return _pick(r)[0] if len(r) else np.nan


def snapshots(facts: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, filing date): the state built from every fact filed on or before that date. Columns:
    symbol, filed, be, be_end, fye, ni, gp, assets, assets_prior, cfo, flt, flt_end."""
    out = []
    for sym, g in facts.groupby("symbol", sort=True):
        annual = g["days"].between(*ANNUAL_DAYS)
        inst = g["start"].isna()
        parts = {it: (g[(g["item"] == it) & (inst if it in ("equity", "assets", "float") else annual)])
                 for it in CONCEPTS}
        for e in sorted(g["filed"].unique()):
            k = {it: p[p["filed"] <= e] for it, p in parts.items()}
            be, be_end = _latest(k["equity"])
            ni, fye = _latest(k["ni"])
            gp = _at(k["gp"], fye, 10)
            if np.isnan(gp):
                gp = _at(k["rev"], fye, 10) - _at(k["cogs"], fye, 10)
            flt, flt_end = _latest(k["float"])
            out.append((sym, e, be, be_end, fye, ni, gp, _at(k["assets"], fye, 10),
                        _at(k["assets"], fye - pd.Timedelta(days=365) if pd.notna(fye) else fye, 20),
                        _at(k["cfo"], fye, 10), flt, flt_end))
    cols = ["symbol", "filed", "be", "be_end", "fye", "ni", "gp", "assets", "assets_prior", "cfo", "flt", "flt_end"]
    return pd.DataFrame(out, columns=cols)


def point_in_time(rows: pd.DataFrame, snaps: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """The five factors for each (date, symbol) of ``rows``, from the last snapshot filed strictly before the date.
    ``prices``: symbol, date, close (adjusted). Returns rows' date, symbol plus FACTORS and ``mv``."""
    r = rows[["date", "symbol"]].copy()
    r["date"] = pd.to_datetime(r["date"])
    r["_i"] = np.arange(len(r))
    s = snaps.sort_values("filed").copy()
    s["filed"] = pd.to_datetime(s["filed"])
    m = pd.merge_asof(r.sort_values("date"), s, left_on="date", right_on="filed", by="symbol",
                      allow_exact_matches=False, direction="backward")
    px = prices[["symbol", "date", "close"]].assign(date=lambda x: pd.to_datetime(x["date"]))
    m = m.merge(px.rename(columns={"close": "_c"}), on=["symbol", "date"], how="left")
    fe = m[["_i", "symbol", "flt_end"]].dropna().sort_values("flt_end")
    fe = pd.merge_asof(fe, px.sort_values("date").rename(columns={"date": "flt_end", "close": "_cf"}),
                       on="flt_end", by="symbol", direction="backward")
    m = m.merge(fe[["_i", "_cf"]], on="_i", how="left").sort_values("_i")
    age = lambda c: (m["date"] - m[c]).dt.days  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        mv = (m["flt"] * m["_c"] / m["_cf"]).where(age("flt_end") <= MAX_FLOAT_AGE_DAYS)
        mv = mv.where(mv > 0)
        fresh = age("fye") <= MAX_AGE_DAYS
        be = m["be"].where((age("be_end") <= MAX_AGE_DAYS) & (m["be"] > 0))
        out = pd.DataFrame({"date": m["date"].to_numpy(), "symbol": m["symbol"].to_numpy(), "mv": mv.to_numpy()})
        out["bm"] = (be / mv).to_numpy()
        out["ep"] = (m["ni"].where(fresh) / mv).to_numpy()
        a = m["assets"].where(m["assets"] > 0)
        ap = m["assets_prior"].where(m["assets_prior"] > 0)
        out["gpa"] = (m["gp"] / a).where(fresh).to_numpy()
        out["ag"] = (a / ap - 1).where(fresh).to_numpy()
        out["acc"] = ((m["ni"] - m["cfo"]) / ((a + ap) / 2)).where(fresh).to_numpy()
    return out.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
