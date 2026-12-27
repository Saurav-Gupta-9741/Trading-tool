"""Load NSE daily bhavcopy files ("sec_bhavdata_full_DDMMYYYY.csv", NSE's full bhavcopy with delivery data) from a
local folder, for example a clone of a public GitHub mirror, when NSE's own site cannot be reached.

What this builds, all from the bhavcopy itself:

* prices: EQ-series daily OHLC, volume, traded value, delivery % for every stock that was ever liquid enough to matter.
* corporate actions: NSE writes the adjusted previous close (PREV_CLOSE) on an ex-date. The ratio between the last
  close we have and that PREV_CLOSE is the split / bonus / rights factor, so splits and bonuses are found exactly, with
  no hard-coded list. Where the mirror misses the day before an ex-date, the price-and-volume detector fills in.
* index: NIFTYBEES (the Nifty 50 ETF) stands in for the Nifty 50 index. It tracks the index closely, minus fees. Its
  price keeps the dividends the fund receives (close to a total-return index), while stock prices here are adjusted
  only for splits, bonuses and rights (dividends left out, as in the bhavcopy). Comparisons of stock books with this
  index are therefore tilted against the stocks by about their dividend yield; stock-vs-stock comparisons are not.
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

NOT_STOCKS = re.compile(
    r"(BEES$|ETF|^LIQUID|CASE$|IETF|IWIN$"
    # fund-house prefix + gold, silver, Nifty, Sensex, bank-Nifty, liquid, alpha, PSU-bank tracker
    r"|^(AXIS|HDFC|ICICI|KOTAK|REL|SETF|TATA|SBI|BSL|ABSL|IDBI|LIC|IVZIN|UTI|DSP|MIRAE|EDEL|MOTI|QUANTUM|NIP)"
    r"(GOLD|SILV|NIF|SENS|BANKN|LIQ|ALPHA|PSUBK)"
    r"|^GOLD(1|SHARE|ADD|AXIS|BETA)$|^SILVER1?$|^TATSILV$|^NIFTY(1|IETF)$|^SETF"
    r"|^(ICICIB22|PSUBANK|ALPHA|RETFMID150|MON100|MAFANG|N100|NV20)$|^IPRU\d)")
KEEP = ["SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
        "TTL_TRD_QNTY", "DELIV_PER"]


# The same shares trade in EQ, or in BE / BZ (trade-for-trade, delivery only) while the exchange keeps a company
# under surveillance or it misses a filing. A stock moved to BE for a few months is still listed and still trades;
# reading EQ alone left a hole in its series and one huge fake "overnight" move across it.
SERIES = {"EQ": 0, "BE": 1, "BZ": 2}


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
    ser = df["SERIES"].str.strip()
    df, ser = df[ser.isin(list(SERIES))], ser[ser.isin(list(SERIES))]
    out = pd.DataFrame({"symbol": df["SYMBOL"].str.strip(),
                        "date": pd.to_datetime(df["DATE1"].str.strip(), format="mixed", dayfirst=True),
                        "series_rank": ser.map(SERIES).astype("int8")})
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
    raw = pd.concat(good, ignore_index=True)
    raw = merge_series(raw)
    raw, partial = drop_partial_days(raw)
    raw["symbol"] = raw["symbol"].astype("category")
    info = {"files": len(files), "files_unreadable": len(files) - len(good), "partial_files_dropped": partial,
            "first_date": str(raw["date"].min().date()), "last_date": str(raw["date"].max().date())}
    return raw.reset_index(drop=True), info


def merge_series(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per stock and day: the EQ row if there is one, else its BE, else its BZ row. The mirror also writes a
    holiday's file as a copy of the day before; the same date read twice is one day."""
    raw = raw.sort_values(["symbol", "date", "series_rank"], kind="stable")
    raw = raw.drop_duplicates(["symbol", "date"], keep="first").reset_index(drop=True)
    if "prev_close" in raw and "close" in raw and len(raw):
        # On the day a stock moves between series (EQ -> BE and back), that row's PREV_CLOSE is the new series' own
        # last close, possibly years old (SFCL, 23 Apr 2015: 58.15 against an EQ close of 167.70; it opened at 163),
        # not the close of the row before it here. Read as an adjusted previous close it is a fake split. There the
        # close we have is the previous close; a real change on that day is still found by the price-band test.
        # Only where the row before is the stock's row in the previous file and the mirror holds that file (on a
        # day after a missing file every PREV_CLOSE differs from the close we have, and NSE's may be the adjusted one).
        sym = raw["symbol"].astype(str).to_numpy()
        days = np.sort(raw["date"].unique())
        dno = np.searchsorted(days, raw["date"].to_numpy())
        same = np.r_[False, sym[1:] == sym[:-1]] & (np.r_[-9, np.diff(dno)] == 1)
        srt, _, gflag = calendar_flags(raw[["symbol", "date", "prev_close", "close"]])
        gap_day = raw["date"].isin(set(srt["date"].to_numpy()[gflag])).to_numpy()
        rank = raw["series_rank"].to_numpy()
        prior = np.r_[np.nan, raw["close"].to_numpy("float64")[:-1]]
        pcl = raw["prev_close"].to_numpy("float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            stale = (same & ~gap_day & (rank != np.r_[-1, rank[:-1]]) & np.isfinite(prior)
                     & ~(np.abs(prior / pcl - 1) <= 0.005))
        if stale.any():
            raw.loc[stale, "prev_close"] = prior[stale].astype(raw["prev_close"].dtype)
    return raw.drop(columns="series_rank")


def drop_partial_days(raw: pd.DataFrame, min_share: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    """Drop a day whose file holds under ``min_share`` of the stocks of the 20 files before it (the mirror's file
    for 2022-05-04 has 10 stocks, 2024-11-18 has 255 of ~2,000). Kept, such a day was a hole in almost every stock's
    series that the rest of the pipeline could not see as a missing day; dropped, it is a missing day like any other
    (the next file's PREV_CLOSE still tells the gap tests what happened)."""
    n = raw.groupby("date").size().sort_index()
    base = n.rolling(20, min_periods=5).median().shift(1)
    bad = n.index[(n < min_share * base).to_numpy()]
    return raw[~raw["date"].isin(bad)].reset_index(drop=True), [str(d.date()) for d in bad]


def symbol_changes(raw: pd.DataFrame, band: float = 1.28, gap_move: float = 1.1,
                   max_missing: int = 2) -> dict[str, str]:
    """old symbol -> current symbol, for renames (INFOSYSTCH -> INFY 2011, ZOMATO -> ETERNAL 2025, TATAMOTORS -> TMPV
    2025, ...), found from the bhavcopy alone: on a renamed stock's first day under its new symbol, NSE's PREV_CLOSE is
    the old symbol's last close, and the old symbol traded for the last time in the file before. A new listing's
    PREV_CLOSE is its issue price; it would have to equal, to the paisa, the last close of a stock that stopped
    trading the day before, and open within a price band of it, to be taken for a rename.

    Without this a renamed stock looked like a delisting plus a brand-new listing: the new symbol had no history, so
    a large cap such as Infosys was out of the universe (and its features blank) for a year after each rename."""
    days = pd.DatetimeIndex(np.sort(raw["date"].unique()))
    day_no = pd.Series(np.arange(len(days)), index=days)
    r = raw[["symbol", "date", "prev_close", "open", "close"]].copy()
    r["symbol"] = r["symbol"].astype(str)
    r = r.sort_values(["symbol", "date"])
    first, last = r.groupby("symbol").head(1), r.groupby("symbol").tail(1)
    first = first.assign(d=day_no.reindex(first["date"]).to_numpy())
    last = last.assign(d=day_no.reindex(last["date"]).to_numpy() + 1)
    first, last = first[first["d"] > 0], last[last["d"] < len(days)]
    c = first.merge(last[["symbol", "d", "close"]], on="d", suffixes=("", "_old"))
    c = c[(c["symbol"] != c["symbol_old"]) & (c["close_old"] > 0)
          & ((c["prev_close"] - c["close_old"]).abs() <= 0.0001 * c["close_old"] + 0.001)
          & (np.abs(np.log(c["open"] / c["prev_close"])) < np.log(band))]
    # The mirror misses the file of the day between (RUCHI's last day 11 Jul 2022, the 12th missing, PATANJALI's
    # first 13 Jul, the next file): PREV_CLOSE is then the missing day's close, so it can only be near the old last
    # close. Taken only on a day the mirror is known to miss (most stocks' PREV_CLOSE is not the close we have),
    # across at most ``max_missing`` weekdays (over a long hole, such as 4-16 Dec 2026, many stocks stop and start
    # and a fund listing can land near a stock's old price), with PREV_CLOSE and the open within ``gap_move`` of the
    # old close, an old symbol with a real history (not a rights entitlement, ``-RE``), neither side a fund, and
    # still unique both ways. On the real mirror this adds nine: Amara Raja, Cadila, PVR, Ruchi Soya, Majesco ...
    srt, _, gap_day = calendar_flags(raw[["symbol", "date", "prev_close", "close"]])
    gaps = pd.DatetimeIndex(srt["date"].to_numpy()[gap_day]).unique()
    if len(gaps):
        n_rows = r.groupby("symbol").size()
        c2 = first[first["date"].isin(gaps)].merge(last[["symbol", "d", "close", "date"]], on="d",
                                                    suffixes=("", "_old"))
        between = np.busday_count(c2["date_old"].to_numpy("datetime64[D]"), c2["date"].to_numpy("datetime64[D]")) - 1
        fund = (c2["symbol"].map(lambda x: bool(NOT_STOCKS.search(x)))
                | c2["symbol_old"].map(lambda x: bool(NOT_STOCKS.search(x))))
        c2 = c2[(c2["symbol"] != c2["symbol_old"]) & (c2["close_old"] > 0) & (between <= max_missing)
                & (c2["symbol_old"].map(n_rows).to_numpy() >= 20) & ~c2["symbol_old"].str.endswith("-RE") & ~fund
                & (np.abs(np.log(c2["prev_close"] / c2["close_old"])) < np.log(gap_move))
                & (np.abs(np.log(c2["open"] / c2["close_old"])) < np.log(gap_move))]
        c2 = c2[~c2["symbol"].isin(c["symbol"]) & ~c2["symbol_old"].isin(c["symbol_old"])]
        c = pd.concat([c, c2], ignore_index=True)
    c = c[~c["symbol"].duplicated(keep=False) & ~c["symbol_old"].duplicated(keep=False)]
    step = dict(zip(c["symbol_old"], c["symbol"]))
    out = {}
    for old in step:                       # follow chains (LTI -> LTIM -> LTM) to the latest symbol
        new, seen = step[old], {old}
        while new in step and new not in seen:
            seen.add(new)
            new = step[new]
        out[old] = new
    return out


def apply_symbol_changes(raw: pd.DataFrame, changes: dict[str, str]) -> pd.DataFrame:
    if not changes:
        return raw
    raw = raw.copy()
    sym = raw["symbol"].astype(str)
    raw["symbol"] = sym.map(changes).fillna(sym)
    return raw.sort_values(["symbol", "date"]).reset_index(drop=True)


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


# Share-count factors that Indian companies actually use: a face-value split (10->5, 10->4, 10->2, 10->1, 5->1, and
# 100 for fund units) times a bonus a:b (factor (a+b)/b). Far sparser than every a/b, so a price move seldom lands on
# one by chance; a factor this list misses is still found, at the exchange's own adjusted price (see below).
_SPLITS = (1.0, 2.0, 2.5, 5.0, 10.0, 100.0)
_BONUSES = (1.0, 1.2, 1.25, 4 / 3, 1.5, 5 / 3, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 11.0)
REAL_FACTORS = np.array(sorted({round(a * b, 9) for a in _SPLITS for b in _BONUSES if a * b > 1.1}))
# NSE price bands: no stock may open or trade more than 20% from the previous close (F&O stocks open within their
# dynamic band, which starts narrower). So an open far beyond 20% from the previous session's close is not a market
# move but a base price the exchange reset: a split, bonus, demerger or capital change, or a misprint.
BAND_LIMIT = 1.28      # open more than ~22% below (or above) the previous close: beyond any price band


def _snap(r: np.ndarray, tol: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """Nearest real share-count factor to each ratio (>1) and whether it is within ``tol`` (log distance)."""
    lr = np.log(np.where(np.isfinite(r) & (r > 0), r, 1.0))
    lf = np.log(REAL_FACTORS)
    i = np.clip(np.searchsorted(lf, lr), 1, len(lf) - 1)
    lo, hi = lf[i - 1], lf[i]
    best = np.where(np.abs(lr - lo) <= np.abs(lr - hi), lo, hi)
    return np.exp(best), np.abs(lr - best) < tol


def calendar_flags(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """``raw`` sorted by symbol and date, and per row: ``consecutive`` (the stock also traded in the previous file)
    and ``gap_day`` (the mirror misses the trading day before this file: for most stocks PREV_CLOSE, the missing
    day's close, is not the close we have)."""
    days = pd.DatetimeIndex(np.sort(raw["date"].unique()))
    day_no = pd.Series(np.arange(len(days)), index=days)
    raw = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
    sym = raw["symbol"].astype(str).to_numpy()
    dno = day_no.reindex(raw["date"]).to_numpy()
    consecutive = np.r_[False, np.diff(dno) == 1] & (sym == np.r_[None, sym[:-1]])
    prior = raw.groupby("symbol", observed=True, sort=False)["close"].shift(1).to_numpy("float64")
    ratio = prior / raw["prev_close"].to_numpy("float64")
    off = pd.Series(np.abs(ratio - 1) > 0.005).where(consecutive & np.isfinite(ratio))
    share_off = off.groupby(raw["date"].to_numpy()).mean()
    gap_day = raw["date"].map(share_off > 0.25).fillna(False).to_numpy(bool)
    return raw, consecutive, gap_day


def actions_from_prev_close(raw: pd.DataFrame, min_ratio: float = 1.10, band: float = BAND_LIMIT,
                            max_share_per_day: float = 0.02, hold_days: int = 5, hold_level: float = 0.85,
                            min_price: float = 2.0, long_gap_ratio: float = 2.4) -> pd.DataFrame:
    """Ex-dates and ratios of share-count changes, from the bhavcopy's own PREV_CLOSE and NSE's price bands.

    The mirror's PREV_CLOSE is almost never adjusted (it is the previous session's close even on Titan's 2011 or
    Tata Motors' 2011 split), so three tests are used, each on rows whose stock traded in the previous file:

    * ``prev_close``: on an ordinary day NSE did adjust PREV_CLOSE (our previous close / PREV_CLOSE > ``min_ratio``).
    * ``price_band`` / ``price_band_raw``: the open and close are both beyond the price band from PREV_CLOSE (the
      previous session's close), the price stays there for ``hold_days`` closes and does not just return to where it was before one odd close
      (a misprint, and its undoing, snap back), and at most
      ``max_share_per_day`` of all stocks do so that day (a broken file is not a wave of splits). The ratio is the
      nearest real split/bonus factor when the open lands within 4% of one, else PREV_CLOSE / open, the exchange's
      own reset (a demerger or an odd ratio; at worst one overnight move is lost). Consolidations work the same way.
    * ``prev_close_after_gap``: the mirror misses the previous trading day(s) (a "gap day": PREV_CLOSE, the missing
      day's close, differs from our previous close for most stocks). A change on the missing day shows as our
      previous close / PREV_CLOSE, divided by that day's market median; it is kept only when beyond the band
      compounded over the missing weekdays, on a real factor, and held afterwards; over a longer hole, a fall of more
      than ``long_gap_ratio`` x the market's (or 1.8x landing on a real factor) that holds and lifts share volume.

    * after a short hole of the stock's own (1-5 sessions): an adjusted PREV_CLOSE or an open beyond the band from
      our last close, held, and on a real factor.

    Prices below ``min_price`` are skipped: one tick there is more than a band. A missed day cannot be told apart from
    a holiday, so smaller changes inside a long hole of the mirror (May-June 2025) are missed."""
    raw, consecutive, gap_day = calendar_flags(raw)
    sym = raw["symbol"].astype(str).to_numpy()
    g = raw.groupby("symbol", observed=True, sort=False)
    prior = g["close"].shift(1).to_numpy("float64")
    pcl = raw["prev_close"].to_numpy("float64")
    opn = raw["open"].to_numpy("float64")
    cls = raw["close"].to_numpy("float64")
    # closes over the next `hold_days` rows (ex-date included), for the "it held" test
    fwd = pd.Series(cls).groupby(sym).transform(lambda c: c[::-1].rolling(hold_days, min_periods=2).median()[::-1])
    fwd = fwd.to_numpy("float64")
    # and the closes up to the previous session: a jump that only takes the price back to where it was before one
    # odd previous close is a misprint being undone (a run-up into an ex-date is not: the price does not go back)
    back = pd.Series(cls).groupby(sym).transform(lambda c: c.rolling(hold_days, min_periods=1).median().shift(1))
    back = back.to_numpy("float64")
    lim = np.log(1 / hold_level)
    undo = (np.abs(np.log(fwd / back)) < lim) & (np.abs(np.log(prior / back)) >= lim)
    steady = ~undo
    t = pd.DataFrame({"date": raw["date"].to_numpy(), "ratio": prior / pcl, "consecutive": consecutive})
    ok = consecutive & np.isfinite(t["ratio"].to_numpy()) & (pcl > 0)
    med = pd.Series(t["ratio"].where(ok)).groupby(t["date"]).median()
    mkt = t["date"].map(med).to_numpy("float64")
    priced = ok & (pcl >= min_price) & (prior >= min_price)

    # 1. NSE adjusted PREV_CLOSE on an ordinary day
    r1 = t["ratio"].to_numpy("float64")
    use = np.where(priced & ~gap_day & (r1 > min_ratio), r1, np.nan)
    kind = np.where(np.isfinite(use), "prev_close", "")

    # 2. open and close beyond the price band from the previous session's close, and held
    fo, fc, fh = pcl / opn, pcl / cls, pcl / fwd
    down = (fo > band) & (fc > 1 / hold_level) & (fh > 1 / hold_level)
    up = (fo < 1 / band) & (fc < hold_level) & (fh < hold_level)
    breach = priced & steady & ~np.isfinite(use) & (down | up)
    wave = pd.Series(breach).groupby(t["date"]).transform("mean").to_numpy() > max_share_per_day
    breach &= ~wave
    mag = np.where(fo >= 1, fo, 1 / fo)
    near, on = _snap(mag)
    r2 = np.where(on, near, mag)
    r2 = np.where(fo >= 1, r2, 1 / r2)
    kind = np.where(breach, np.where(on, "price_band", "price_band_raw"), kind)
    use = np.where(breach, r2, use)

    # 3. a share-count change on a day the mirror misses
    prev_date = pd.Series(raw["date"]).groupby(sym).shift(1)
    pd_ok = prev_date.notna().to_numpy()
    wd = np.zeros(len(raw), int)
    wd[pd_ok] = np.busday_count(prev_date[pd_ok].to_numpy("datetime64[D]"),
                                raw["date"].to_numpy("datetime64[D]")[pd_ok]) - 1     # weekdays strictly between
    adj = r1 / mkt
    near3, on3 = _snap(np.where(adj > 1, adj, 1.0))
    held = (prior / fwd) > (1 / hold_level)
    gap_hit = priced & gap_day & ~np.isfinite(use) & (wd >= 1) & (adj > band ** np.maximum(wd, 1)) & on3 & held
    # Over a long hole (weeks: 2025) the band compounds to nothing. There a fall of more than ``long_gap_ratio`` x
    # the market's, held afterwards, whose share volume rose with it (a split multiplies the share count; a crash of
    # that size seldom lifts volume as much), is taken as a change. Ratio: a real factor if within 4%, else the move
    # relative to the market (the stock's own move across the hole is then lost, not turned into a fake crash).
    vol = pd.Series(raw["volume"].to_numpy("float64"))
    v_after = vol.groupby(sym).transform(lambda v: v[::-1].rolling(10, min_periods=2).median()[::-1]).to_numpy()
    v_before = vol.groupby(sym).transform(lambda v: v.rolling(20, min_periods=5).median().shift(1)).to_numpy()
    vr = v_after / v_before
    long_hit = (priced & gap_day & ~np.isfinite(use) & ~gap_hit & (wd >= 2) & held & (vr > adj / 2.5)
                & ((adj > long_gap_ratio) | ((adj > 1.8) & on3)))
    kind = np.where(gap_hit | long_hit, "prev_close_after_gap", kind)
    use = np.where(gap_hit, near3, np.where(long_hit, np.where(on3, near3, adj), use))

    # 4. the first row after a short hole of the stock's own (a few sessions suspended around a split or a
    #    consolidation): NSE's PREV_CLOSE, if it adjusted it, or the open, beyond the band from our last close,
    #    held, and on a real factor (the hole hides the market's move, so an odd ratio is not trusted here)
    days_all = pd.DatetimeIndex(np.sort(raw["date"].unique()))
    dn = pd.Series(np.arange(len(days_all)), index=days_all).reindex(raw["date"]).to_numpy()
    own_hole = np.r_[0, np.diff(dn)] - 1
    short = ~consecutive & (sym == np.r_[None, sym[:-1]]) & (own_hole >= 1) & (own_hole <= 5) \
        & (pcl >= min_price) & (prior >= min_price) & ~np.isfinite(use)
    r4 = np.where(np.abs(np.log(r1)) > np.log(band), r1, np.where(np.abs(np.log(r1)) < 0.005, fo, np.nan))
    hold4 = np.where(r4 > 1, prior / fwd > 1 / hold_level, prior / fwd < hold_level)
    mag4 = np.where(r4 >= 1, r4, 1 / r4)
    near4, on4 = _snap(np.where(np.isfinite(mag4), mag4, 1.0))
    hit4 = short & np.isfinite(r4) & (mag4 > band) & on4 & hold4 & steady
    kind = np.where(hit4, np.where(np.abs(np.log(r1)) > np.log(band), "prev_close", "price_band"), kind)
    use = np.where(hit4, np.where(r4 >= 1, near4, 1 / near4), use)

    m = np.isfinite(use)
    return pd.DataFrame({"symbol": sym[m], "ex_date": raw["date"].to_numpy()[m], "ratio": use[m].astype(float),
                         "kind": kind[m]}).reset_index(drop=True)


def sector_series(prices: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight sector indices (date x sector), built from the stocks themselves. Each day uses only that day's
    returns, so there is no look-ahead."""
    p = prices[["date", "symbol", "close"]].merge(meta[["symbol", "sector"]], on="symbol", how="inner")
    p = p[p["sector"] != "UNKNOWN"].sort_values(["symbol", "date"])
    p["r"] = np.log(p["close"]).groupby(p["symbol"]).diff().clip(-0.25, 0.25)
    p["r"] = np.expm1(p["r"])  # average the simple returns (an equal-weight basket), then back to log
    w = np.log1p(p.groupby(["date", "sector"])["r"].mean().unstack().sort_index()).fillna(0.0)
    return (1000 * np.exp(w.cumsum())).reset_index()


def build(folder: Path, start: str = "2010-01-01", top: int = 150, min_days: int = 120, workers: int = 4) -> dict:
    from ce.data.clean import adjust_for_actions, clean_prices, detect_corporate_actions
    from ce.data.store import sector_map

    raw, info = read_folder(folder, start, workers)
    changes = symbol_changes(raw)
    raw = apply_symbol_changes(raw, changes)
    keep = liquid_symbols(raw, top, min_days)
    raw = raw[raw["symbol"].astype(str).isin(keep)].copy()
    raw["symbol"] = raw["symbol"].astype(str)
    acts = actions_from_prev_close(raw)
    # The price-and-volume detector guesses; it is only asked where the price-band test cannot speak: on the first
    # row after a stock's own hole (suspension) and on a day after a file the mirror misses.
    raw, consecutive, gap_day = calendar_flags(raw)
    det = detect_corporate_actions(raw)
    if len(det):
        unsure = set(zip(raw["symbol"][~consecutive | gap_day], raw["date"][~consecutive | gap_day]))
        key = set(zip(acts["symbol"], acts["ex_date"]))
        det = det[[k in unsure and k not in key for k in zip(det["symbol"], det["ex_date"])]]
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
    prices, acts_used, rep = clean_prices(prices_raw, acts[acts["symbol"] != INDEX_SYMBOL], detect=False)
    index = idx_adj[["date", "close"]].sort_values("date").reset_index(drop=True)
    r = np.log(index["close"]).diff()
    vol20 = r.rolling(20, min_periods=15).std() * np.sqrt(252) * 100
    macro = pd.DataFrame({"date": index["date"], "vix": vol20})
    meta = sector_map(prices["symbol"].unique())
    former = pd.DataFrame({"old": list(changes), "symbol": list(changes.values())})
    if len(former):                       # a renamed stock keeps the sector listed under any of its former symbols
        known = sector_map().rename(columns={"symbol": "old", "sector": "old_sector"})
        f = former.merge(known, on="old").drop_duplicates("symbol").set_index("symbol")["old_sector"]
        miss = meta["sector"].eq("UNKNOWN") & meta["symbol"].isin(f.index)
        meta.loc[miss, "sector"] = meta.loc[miss, "symbol"].map(f)
    sectors = sector_series(prices, meta)
    all_days = pd.bdate_range(index["date"].min(), index["date"].max())
    info.update({"symbols_kept": int(prices["symbol"].nunique()), "rows": int(len(prices)),
                 "corporate_actions": int(len(acts_used) if acts_used is not None else 0),
                 "weekdays_without_a_file": int(len(all_days) - index["date"].nunique()),
                 "symbol_changes": len(changes),
                 "gap_days": [str(d.date()) for d in sorted(set(raw["date"][gap_day]))],
                 "corporate_actions_by_kind": {k: int(v) for k, v in acts_used["kind"].value_counts().items()}
                 if acts_used is not None and len(acts_used) else {},
                 "data_checks": rep.issues})
    source = (f"NSE full bhavcopy via a public GitHub mirror ({info['first_date']} to {info['last_date']}); "
              f"index = NIFTYBEES; volatility regime = NIFTYBEES 20-day realised vol (India VIX not available)")
    return {"prices": prices, "corp_actions": acts_used, "index": index, "macro": macro, "sectors": sectors,
            "meta": meta, "results_calendar": pd.DataFrame(columns=["symbol", "date"]),
            "source": pd.DataFrame({"source": [source], "checks": [str(info)]}), "_info": info}
