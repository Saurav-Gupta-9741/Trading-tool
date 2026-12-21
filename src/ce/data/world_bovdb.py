"""Brazil (B3) from BovDB v1: daily quotes of every equity traded on B3, 1995-2020, delisted ones included.

Source: https://github.com/Ginfofinance/BovDBrepository, folder ``BovdbV1`` (``DataBase_CSV.zip``, unzip it). Licence
CC BY-NC 4.0: non-commercial use only, credit "Cardoso et al. (2021), BovDB, SBBD Dataset Showcase". The data is
not part of this repo and must never be committed.

Expected input (the unzipped ``DataBase_CSV`` folder, anywhere under ``folder``):

* ``ticker.csv``: id_ticker, id_company, ticker, codisi (the ISIN, e.g. BRPETRACNPR6)
* ``price.csv``: id_ticker, date, open, high, low, close, amount_stock (shares traded), volume (BRL traded), factor
  (cumulative split / bonus factor; adjusted price = nominal price / factor). Dividends are NOT in the factor.

What is built: one frame per share line whose ISIN says it is a share (``ACN``) or a unit / deposit certificate of
shares (``CDA``, ``UNT``); BDRs, rights, receipts and fund certificates are left out. Prices are divided by the factor
and shares traded multiplied by it, so close * volume is still the BRL traded that day. Rows are then cleaned like any
world file (``world.read_price_file`` rules). Sectors come from an optional FinanceDatabase equities file
(``database/equities/SAO.csv`` of https://github.com/JerBouma/FinanceDatabase, MIT), matched on ISIN, or on the
ticker where that file has no ISIN.

Survivorship: BovDB lists every stock that traded, so stocks that were later delisted are in it. Only the loader's
own ``min_days`` filter drops short-lived ones (a smaller ``min_days`` keeps more of them).

Run: ``python -m ce.data.world FOLDER --format bovdb --source world_br --start 2000-01-01 --min-days 756 --top 150
--sectors SAO.csv``
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ce.data import world

log = logging.getLogger(__name__)

SHARE_KINDS = ("ACN", "CDA", "UNT")  # ISIN characters 7-9: share, deposit certificate (units), unit
LICENCE = "BovDB v1 (Cardoso et al. 2021, SBBD), CC BY-NC 4.0, non-commercial research use only"


def _find(folder: Path, name: str) -> Path:
    hits = sorted(Path(folder).rglob(name))
    if not hits:
        raise FileNotFoundError(f"no {name} under {folder} (unzip BovdbV1/DataBase_CSV.zip there)")
    return hits[0]


def read_tickers(folder: Path) -> pd.DataFrame:
    """id_ticker, symbol, isin of the share lines (``SHARE_KINDS``)."""
    t = pd.read_csv(_find(folder, "ticker.csv"), dtype={"ticker": str, "codisi": str})
    t["isin"] = t["codisi"].fillna("").str.strip().str.upper()
    t = t[t["isin"].str[6:9].isin(SHARE_KINDS)]
    t["symbol"] = t["ticker"].map(world.norm_symbol)
    return t[["id_ticker", "symbol", "isin"]].drop_duplicates("symbol").reset_index(drop=True)


def fix_level_shifts(df: pd.DataFrame, min_ratio: float = 5.0, window: int = 10) -> tuple[pd.DataFrame, int]:
    """Back-adjust price-level jumps that the file's factor missed (reverse splits and unit changes, e.g. ELPL4 on
    21 Dec 2010: x302 overnight). A jump counts only when the open is at least ``min_ratio`` times (or at most
    1/``min_ratio`` of) the previous close AND the level stays shifted: the median close of the next ``window`` days
    over the median of the previous ``window`` days is also beyond ``min_ratio``. A genuine one-day spike that reverts
    is left alone (and flagged later by the gap checks).
    Earlier prices are multiplied by the jump ratio, volume divided, so returns across the jump are about zero.
    Uses the whole file, as any split adjustment does: it changes the price scale only, not what was knowable."""
    df = df.sort_values("date").reset_index(drop=True)
    n = 0
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float)
    for i in range(1, len(df)):
        r = o[i] / c[i - 1]
        if min_ratio > r > 1 / min_ratio:
            continue
        nxt = c[i: i + window]
        prv = c[max(0, i - window): i]
        if len(nxt) < 3 or len(prv) < 3:
            continue
        lv = np.median(nxt) / np.median(prv)
        if min_ratio > lv > 1 / min_ratio:
            continue
        for col in ("open", "high", "low", "close"):
            df.loc[: i - 1, col] = df.loc[: i - 1, col] * r
        df.loc[: i - 1, "volume"] = df.loc[: i - 1, "volume"] / r
        c = df["close"].to_numpy(float)
        n += 1
    return df, n


def read_frames(folder: Path) -> tuple[list[pd.DataFrame], int, pd.DataFrame]:
    """(one clean frame per share line, rows dropped by the cleaning, the ticker table)."""
    tick = read_tickers(folder)
    p = pd.read_csv(_find(folder, "price.csv"), usecols=["id_ticker", "date", "open", "high", "low", "close",
                                                        "amount_stock", "factor"])
    p = p.merge(tick[["id_ticker", "symbol"]], on="id_ticker", how="inner")
    f = pd.to_numeric(p["factor"], errors="coerce")
    f = f.where(f > 0)                                  # a missing or bad factor makes the row bad, not unadjusted
    out = pd.DataFrame({"Date": p["date"]})
    for c in ("open", "high", "low", "close"):
        out[c.capitalize()] = pd.to_numeric(p[c], errors="coerce") / f
    out["Volume"] = pd.to_numeric(p["amount_stock"], errors="coerce") * f
    out["symbol"] = p["symbol"]
    frames, dropped = [], 0
    for sym, g in out.groupby("symbol", sort=True):
        df, nd = world.clean_price_frame(g.drop(columns="symbol"), sym)
        dropped += nd
        df, _ = fix_level_shifts(df)
        if len(df):
            frames.append(df)
    return frames, dropped, tick


def read_sectors(paths: list[Path], tick: pd.DataFrame) -> pd.DataFrame:
    """symbol, sector, country from FinanceDatabase equities files (symbol like PETR4.SA, sector, isin, country)."""
    rows = []
    for p in paths:
        m = pd.read_csv(p, dtype=str)
        low = {c.strip().lower(): c for c in m.columns}
        if "symbol" not in low or "sector" not in low:
            log.warning("skip %s: no symbol / sector column", p)
            continue
        rows.append(pd.DataFrame({
            "tk": m[low["symbol"]].fillna("").str.replace(r"\.SA$", "", regex=True).map(world.norm_symbol),
            "isin": m[low["isin"]].fillna("").str.strip().str.upper() if "isin" in low else "",
            "sector": m[low["sector"]].fillna("").str.strip(),
            "country": m[low["country"]].fillna("").str.strip() if "country" in low else ""}))
    if not rows:
        return pd.DataFrame(columns=["symbol", "sector", "country"])
    fdb = pd.concat(rows, ignore_index=True)
    fdb = fdb[fdb["sector"] != ""]
    by_isin = fdb[fdb["isin"] != ""].drop_duplicates("isin").set_index("isin")
    by_tick = fdb[fdb["isin"] == ""].drop_duplicates("tk").set_index("tk")  # ticker only when the file has no ISIN
    sec, cty = [], []
    for s, i in zip(tick["symbol"], tick["isin"]):
        r = by_isin.loc[i] if i in by_isin.index else (by_tick.loc[s] if s in by_tick.index else None)
        sec.append(np.nan if r is None else r["sector"])
        cty.append("" if r is None else r["country"])
    m = pd.DataFrame({"symbol": tick["symbol"], "sector": sec, "country": cty})
    m["sector"] = m["sector"].fillna("UNKNOWN").str.upper().str.replace(r"[^A-Z0-9]+", "_", regex=True).str.strip("_")
    return m


def build(folder: Path, start: str = "2000-01-01", end: str | None = None, top: int = 150, min_days: int = 756,
          rank_days: int = 252, sector_files: list[Path] | None = None, region: str = "world_br") -> dict:
    frames, dropped, tick = read_frames(folder)
    sec = read_sectors([Path(p) for p in (sector_files or [])], tick)
    note = (f"B3 (Brazil) daily quotes from {LICENCE}; prices in BRL divided by the split/bonus factor (not "
            f"dividend-adjusted). Includes stocks that were later delisted (survivorship only from the {min_days}-day "
            f"history filter).")
    return world.build_from_frames(frames, sec, start, end, top, min_days, rank_days, region, note,
                                   files=len(tick), dropped=dropped,
                                   list_names=[Path(p).name for p in (sector_files or [])])
