"""Load NSE daily bhavcopy files ("sec_bhavdata_full_DDMMYYYY.csv", NSE's full bhavcopy with delivery data) from a
local folder, for example a clone of a public GitHub mirror, when NSE's own site cannot be reached.

What this builds, all from the bhavcopy itself:

* prices: EQ-series daily OHLC, volume, traded value, delivery % for every stock that was ever liquid enough to matter.
* corporate actions: NSE writes the adjusted previous close (PREV_CLOSE) on an ex-date. The ratio between the last
  close we have and that PREV_CLOSE is the split / bonus / rights factor, so splits and bonuses are found exactly, with
  no hard-coded list. Where the mirror misses the day before an ex-date, the price-and-volume detector fills in.
* index: NIFTYBEES (the Nifty 50 ETF) stands in for the Nifty 50 index. It tracks the index closely, minus fees.
* volatility regime: 20-day realised volatility of NIFTYBEES stands in for India VIX, which is not in the bhavcopy.
* sector series: equal-weight daily return of the liquid stocks in each sector (sector labels from config), so the
  sector features need no outside index feed.

A third-party mirror is not NSE itself: the data checks in ce.data.clean still run, and reports name the source.
"""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
INDEX_SYMBOL = "NIFTYBEES"
# Exchange-traded funds share the EQ series with stocks. Their names follow fund-house conventions (…BEES, …ETF,
# LIQUID…, …CASE); they are funds, not companies, and are kept out of the stock universe.
import re  # noqa: E402

NOT_STOCKS = re.compile(r"(BEES$|ETF$|^LIQUID|CASE$|^GOLD1$|IETF)")
KEEP = ["SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
        "TTL_TRD_QNTY", "DELIV_PER"]


def _read_one(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path, skipinitialspace=True, dtype=str)
    except Exception as e:  # unreadable file: skipped and counted by the caller
        log.warning("skip %s: %s", path, e)
        return None
    df.columns = [c.strip().upper() for c in df.columns]
    if not set(KEEP) <= set(df.columns):
        return None
    df = df[KEEP]
    df = df[df["SERIES"].str.strip() == "EQ"]
    out = pd.DataFrame({"symbol": df["SYMBOL"].str.strip(),
                        "date": pd.to_datetime(df["DATE1"].str.strip(), format="mixed", dayfirst=True)})
    for src, dst in (("PREV_CLOSE", "prev_close"), ("OPEN_PRICE", "open"), ("HIGH_PRICE", "high"),
                     ("LOW_PRICE", "low"), ("CLOSE_PRICE", "close"), ("TTL_TRD_QNTY", "volume"),
                     ("DELIV_PER", "delivery_pct")):
        out[dst] = pd.to_numeric(df[src].str.strip(), errors="coerce").astype("float32")
    return out


def read_folder(folder: Path, start: str | None = None, workers: int = 4) -> tuple[pd.DataFrame, dict]:
    files = sorted(Path(folder).glob("sec_bhavdata_full_*.csv"))
    if start:
        s0 = pd.Timestamp(start)
        files = [f for f in files if pd.Timestamp(f.stem[-4:] + f.stem[-6:-4] + f.stem[-8:-6]) >= s0]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_read_one, map(str, files), chunksize=32))
    good = [p for p in parts if p is not None and len(p)]
    raw = pd.concat(good, ignore_index=True).drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    raw["symbol"] = raw["symbol"].astype("category")
    info = {"files": len(files), "files_unreadable": len(files) - len(good),
            "first_date": str(raw["date"].min().date()), "last_date": str(raw["date"].max().date())}
    return raw.reset_index(drop=True), info


def liquid_symbols(raw: pd.DataFrame, top: int = 250, min_days: int = 60) -> set[str]:
    """Symbols that ranked in the top `top` by daily traded value on at least one day on which they already had
    `min_days` rows of history (`min_days` is a history requirement, not a count of liquid days).

    The test for each day uses only that day's traded values and the stock's rows up to that day, so a stock is kept
    or dropped for what it looked like at the time, never for what happened to it later: a short-lived name that was
    briefly very liquid and then collapsed or was delisted stays in the pool. Keeping a stock's whole history (not
    only its liquid days) avoids holes in its series; the point-in-time universe then decides on which days it is
    eligible. A dropped name failed the test on every day, so on any date it had also failed it on every day up to
    then: dropping it uses no later information. With `top` comfortably above the universe size and `min_days` no
    longer than the universe's own history requirement, such a name is in practice never a point-in-time pick."""
    r = raw[["symbol", "date"]].copy()
    r["tv"] = raw["close"].astype("float64") * raw["volume"].astype("float64")
    rank = r["tv"].groupby(r["date"]).rank(ascending=False, method="first")
    age = r.sort_values("date").groupby("symbol", observed=True).cumcount().reindex(r.index) + 1
    hit = (rank <= top) & (age >= min_days)
    ever = hit.groupby(r["symbol"], observed=True).any()
    keep = {x for x in ever[ever].index.astype(str) if not NOT_STOCKS.search(x)}
    return keep | {INDEX_SYMBOL}


def _simple_ratios(lo: float = 1.15) -> np.ndarray:
    """Split and bonus factors: a/b with small whole numbers (bonus 1:3 = 4/3, 1:1 = 2, split 5:1 = 5, ...)."""
    r = {a / b for b in range(1, 6) for a in range(1, 51) if a / b >= lo}
    return np.array(sorted(r))


def actions_from_prev_close(raw: pd.DataFrame, min_ratio: float = 1.10, max_share_per_day: float = 0.02,
                            frac_tol: float = 0.006) -> pd.DataFrame:
    """Ex-dates and ratios from NSE's adjusted previous close.

    On an ordinary day (the stock's previous row is the previous file and the market as a whole did not "jump"),
    any ratio above ``min_ratio`` is an action. After a day the mirror is missing, NSE's PREV_CLOSE is the close of
    the missing day, so the ratio also carries those days' market move. There the ratio is first divided by that
    day's median ratio across all stocks, and only kept when it then sits within ``frac_tol`` of a split/bonus factor
    (a/b with small whole numbers): ordinary price moves almost never land on one so exactly."""
    days = pd.DatetimeIndex(np.sort(raw["date"].unique()))
    day_no = pd.Series(np.arange(len(days)), index=days)
    raw = raw.sort_values(["symbol", "date"])
    g = raw.groupby("symbol", observed=True, sort=False)
    prev_c = g["close"].shift(1).to_numpy("float64")
    ratio = prev_c / raw["prev_close"].to_numpy("float64")
    dno = day_no.reindex(raw["date"]).to_numpy()
    consecutive = np.r_[False, np.diff(dno) == 1] & (raw["symbol"].to_numpy() == np.r_[None, raw["symbol"].to_numpy()[:-1]])
    t = pd.DataFrame({"symbol": raw["symbol"].astype(str).to_numpy(), "date": raw["date"].to_numpy(), "ratio": ratio,
                      "consecutive": consecutive})
    t = t[np.isfinite(t["ratio"]) & (t["ratio"] > 0)]
    med = t.groupby("date")["ratio"].median()
    share = (t["ratio"] > min_ratio).groupby(t["date"]).mean()
    t["mkt"] = t["date"].map(med)
    gap_day = t["date"].map((share > max_share_per_day) | ((med - 1).abs() > 0.003))
    normal = t["consecutive"] & ~gap_day
    keep = normal & (t["ratio"] > min_ratio)
    adj = t["ratio"] / t["mkt"]
    fr = _simple_ratios()
    near = fr[np.clip(np.searchsorted(fr, adj.to_numpy()), 0, len(fr) - 1)]
    near2 = fr[np.clip(np.searchsorted(fr, adj.to_numpy()) - 1, 0, len(fr) - 1)]
    best = np.where(np.abs(adj / near - 1) < np.abs(adj / near2 - 1), near, near2)
    on_frac = np.abs(adj / best - 1) < frac_tol
    keep_gap = ~normal & (adj > 1.15) & on_frac
    t["use"] = np.where(keep, t["ratio"], np.where(keep_gap, best, np.nan))
    a = t[np.isfinite(t["use"])]
    acts = pd.DataFrame({"symbol": a["symbol"], "ex_date": a["date"], "ratio": a["use"].astype(float),
                         "kind": np.where(keep[a.index], "prev_close", "prev_close_after_gap")})
    return acts.reset_index(drop=True)


def sector_series(prices: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight sector indices (date x sector), built from the stocks themselves. Each day uses only that day's
    returns, so there is no look-ahead."""
    p = prices[["date", "symbol", "close"]].merge(meta[["symbol", "sector"]], on="symbol", how="inner")
    p = p[p["sector"] != "UNKNOWN"].sort_values(["symbol", "date"])
    p["r"] = np.log(p["close"]).groupby(p["symbol"]).diff().clip(-0.25, 0.25)
    w = p.groupby(["date", "sector"])["r"].mean().unstack().sort_index().fillna(0.0)
    return (1000 * np.exp(w.cumsum())).reset_index()


def build(folder: Path, start: str = "2010-01-01", top: int = 150, min_days: int = 120, workers: int = 4) -> dict:
    from ce.data.clean import adjust_for_actions, clean_prices, detect_corporate_actions
    from ce.data.store import sector_map

    raw, info = read_folder(folder, start, workers)
    keep = liquid_symbols(raw, top, min_days)
    raw = raw[raw["symbol"].astype(str).isin(keep)].copy()
    raw["symbol"] = raw["symbol"].astype(str)
    acts = actions_from_prev_close(raw)
    det = detect_corporate_actions(raw)
    if len(det):
        key = set(zip(acts["symbol"], acts["ex_date"]))
        det = det[[k not in key for k in zip(det["symbol"], det["ex_date"])]]
        acts = pd.concat([acts, det], ignore_index=True)
    # older files carry no delivery data (written as 0): treat a day with no delivery numbers at all as missing
    zero_day = raw.groupby("date")["delivery_pct"].transform("max") <= 0
    raw.loc[zero_day, "delivery_pct"] = np.nan
    raw["delivery_pct"] = raw["delivery_pct"] / 100
    raw["traded_value"] = raw["close"].astype("float64") * raw["volume"].astype("float64")
    base = raw.drop(columns="prev_close")
    for c in ("open", "high", "low", "close", "volume", "delivery_pct"):
        base[c] = base[c].astype("float64")
    idx_raw = base[base["symbol"] == INDEX_SYMBOL]
    idx_adj = adjust_for_actions(idx_raw, acts[acts["symbol"] == INDEX_SYMBOL])
    prices_raw = base[base["symbol"] != INDEX_SYMBOL]
    prices, acts_used, rep = clean_prices(prices_raw, acts[acts["symbol"] != INDEX_SYMBOL])
    index = idx_adj[["date", "close"]].sort_values("date").reset_index(drop=True)
    r = np.log(index["close"]).diff()
    vol20 = r.rolling(20, min_periods=15).std() * np.sqrt(252) * 100
    macro = pd.DataFrame({"date": index["date"], "vix": vol20})
    meta = sector_map(prices["symbol"].unique())
    sectors = sector_series(prices, meta)
    all_days = pd.bdate_range(index["date"].min(), index["date"].max())
    info.update({"symbols_kept": int(prices["symbol"].nunique()), "rows": int(len(prices)),
                 "corporate_actions": int(len(acts_used) if acts_used is not None else 0),
                 "weekdays_without_a_file": int(len(all_days) - index["date"].nunique()),
                 "data_checks": rep.issues})
    source = (f"NSE full bhavcopy via a public GitHub mirror ({info['first_date']} to {info['last_date']}); "
              f"index = NIFTYBEES; volatility regime = NIFTYBEES 20-day realised vol (India VIX not available)")
    return {"prices": prices, "corp_actions": acts_used, "index": index, "macro": macro, "sectors": sectors,
            "meta": meta, "results_calendar": pd.DataFrame(columns=["symbol", "date"]),
            "source": pd.DataFrame({"source": [source], "checks": [str(info)]}), "_info": info}
