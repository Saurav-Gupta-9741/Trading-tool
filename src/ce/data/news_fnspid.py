"""Dated US stock headlines from FNSPID (Dong, Fan and Peng 2024, arXiv 2402.06698; huggingface
``Zihan1004/FNSPID``, ``Stock_news/All_external.csv``), scored offline with FinBERT, as point-in-time features for
the monthly rank model. Licence: CC BY-NC 4.0 (non-commercial research only). Raw files stay outside the repo.
Pre-declared test: reports/new_info_plan.md. Option, off by default.

Point in time: FNSPID time stamps are labelled UTC, some feeds may really be US Eastern; either way the true US date
is on or before the labelled calendar date, so a headline labelled with date D is used only on days strictly after D.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NEWS = ["nsent_30", "nsent_7", "ncount_30"]
ROUNDUP_MIN_TICKERS = 3


def clean_headlines(raw: pd.DataFrame) -> pd.DataFrame:
    """raw: columns Date, Article_title, Stock_symbol (FNSPID names). Returns (day, symbol, title): day = labelled
    calendar date; drops headlines shown for ``ROUNDUP_MIN_TICKERS``+ tickers on one day (market round-ups) and keeps
    each (symbol, title) once, at its earliest day."""
    df = pd.DataFrame({"day": pd.to_datetime(raw["Date"].astype(str).str[:10], errors="coerce"),
                       "symbol": raw["Stock_symbol"].astype(str).str.strip().str.upper(),
                       "title": raw["Article_title"].astype(str).str.strip()})
    df = df.dropna(subset=["day"])
    df = df[(df["title"] != "") & (df["title"].str.lower() != "nan")]
    n_tick = df.groupby(["day", "title"])["symbol"].transform("nunique")
    df = df[n_tick < ROUNDUP_MIN_TICKERS]
    df = df.sort_values(["symbol", "title", "day"]).drop_duplicates(["symbol", "title"], keep="first")
    return df.sort_values(["symbol", "day"]).reset_index(drop=True)


def news_features(rows: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """rows: (date, symbol). scored: (day, symbol, score). Returns ``NEWS`` aligned to ``rows``. For a row dated t only
    headlines with day < t's calendar date count (strictly before), within 30 / 7 calendar days. ``ncount_30`` is 0
    (not missing) once the stock has any earlier headline, missing before its first one."""
    out = pd.DataFrame(index=rows.index, columns=NEWS, dtype=float)
    r = rows.assign(_d=pd.to_datetime(rows["date"]).dt.normalize())
    sc = scored.assign(day=pd.to_datetime(scored["day"]).dt.normalize())
    for sym, g in r.groupby("symbol", sort=False):
        h = sc[sc["symbol"] == sym]
        if h.empty:
            continue
        h = h.sort_values("day")
        hd = h["day"].to_numpy("datetime64[ns]")
        cs = np.concatenate([[0.0], np.cumsum(h["score"].to_numpy(float))])
        t = g["_d"].to_numpy("datetime64[ns]")
        hi = np.searchsorted(hd, t, side="left")              # headlines with day < t
        res = {}
        for k, name in ((30, "30"), (7, "7")):
            lo = np.searchsorted(hd, t - np.timedelta64(k, "D"), side="left")   # day >= t - k
            n = hi - lo
            with np.errstate(invalid="ignore", divide="ignore"):
                res[f"nsent_{name}"] = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
            if k == 30:
                res["ncount_30"] = np.where(hi > 0, np.log1p(n), np.nan)
        for c in NEWS:
            out.loc[g.index, c] = res[c]
    return out


def add_news(panel: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """``panel`` with ``NEWS`` raw and within-date ranked (``*_r``)."""
    df = panel.drop(columns=[c for c in NEWS + [f"{c}_r" for c in NEWS] if c in panel]).reset_index(drop=True)
    f = news_features(df[["date", "symbol"]], scored)
    for c in NEWS:
        df[c] = f[c].to_numpy(float)
    g = df.groupby("date")
    for c in NEWS:
        df[f"{c}_r"] = g[c].rank(pct=True)
    return df
