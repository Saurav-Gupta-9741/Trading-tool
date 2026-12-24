"""FX (ECB euro reference rates, re-based to USD) daily prices -> the engine's dict format, as region ``world_fx``.

Source: the European Central Bank's euro foreign exchange reference rates, served by the open-source Frankfurter API
(https://api.frankfurter.dev, e.g. ``/v1/2015-01-01..2015-12-31?base=USD``), which re-bases them to USD. The ECB
publishes them once a day around 16:00 CET (concertation at 14:15 CET) "for information purposes only": they are
REFERENCE rates, not prices anyone could trade at, and they carry no interest (carry), so results here are spot only.

Each "symbol" is one currency against USD, priced as its value in USD (1 / units per USD), so holding it is being
long that currency and short USD. Currencies the ECB stopped quoting (those that joined the euro, the rouble from
March 2022, ...) simply end: they stay in the history (no survivorship cut).

Daily closes only (no open, high, low, volume), handled like this:

* open = the SAME day's close. A decision made at the close of day t is filled at the next bar's open, i.e. at the
  close of day t+1, a full day after the signal (conservative: never at the rate the signal saw).
* high / low = max / min of the previous close and this close (the true range of close-to-close moves).
* a pause in quotes of more than 10 days (ISK was not quoted 2008-2018) splits the currency into two symbols
  (ISK, ISK-2), so no return is measured across it.
* volume: none exists. It is set to 1e6 / close so that traded value is the same for every pair every day: liquidity
  ranking then ties, and with a universe at least as big as the pool every pair is always in it.

Run: ``python -m ce.data.world_fx RAW_DIR [--download]``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ce.data import world

log = logging.getLogger(__name__)

API = "https://api.frankfurter.dev/v1"
USER_AGENT = "research-client/1.0"
FLAT_TRADED_VALUE = 1e6
MAX_GAP_DAYS = 10  # a longer pause in quotes (e.g. ISK, not quoted 2008-2018) splits the currency into two symbols


def download(raw_dir: Path, first_year: int = 2000, last: str | None = None) -> list[Path]:
    """One JSON per calendar year (base USD) into ``raw_dir``; a past year already saved is kept."""
    import requests

    last_ts = pd.Timestamp(last) if last else pd.Timestamp.today().normalize()
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for y in range(first_year, last_ts.year + 1):
        p = raw_dir / f"usd_{y}.json"
        end = min(pd.Timestamp(f"{y}-12-31"), last_ts)
        if not p.exists() or y == last_ts.year:
            r = requests.get(f"{API}/{y}-01-01..{end.date()}", params={"base": "USD"},
                             headers={"User-Agent": USER_AGENT}, timeout=60)
            r.raise_for_status()
            p.write_text(r.text)
        out.append(p)
    return out


def read_rates(paths: list[Path]) -> pd.DataFrame:
    """Frankfurter JSON files (base USD) -> long (date, currency, rate = units per USD)."""
    rows = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        if str(d.get("base", "USD")).upper() != "USD":
            raise ValueError(f"{p}: base {d.get('base')}, expected USD")
        for day, rates in d.get("rates", {}).items():
            for cur, v in rates.items():
                rows.append((day, cur.upper(), v))
    df = pd.DataFrame(rows, columns=["date", "currency", "rate"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df = df.dropna()
    df = df[(df["rate"] > 0) & (df["currency"] != "USD")]
    return df.drop_duplicates(["date", "currency"], keep="last").sort_values(["currency", "date"]).reset_index(drop=True)


def currency_frame(g: pd.DataFrame) -> pd.DataFrame:
    """One currency's (date, rate) rows -> Date/Open/High/Low/Close/Volume in USD per unit (see module doc)."""
    g = g.sort_values("date")
    close = 1.0 / g["rate"].to_numpy(float)
    prev = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({"Date": g["date"].to_numpy(), "Open": close, "High": np.maximum(prev, close),
                         "Low": np.minimum(prev, close), "Close": close, "Volume": FLAT_TRADED_VALUE / close})


def split_gaps(g: pd.DataFrame, cur: str, max_gap_days: int = MAX_GAP_DAYS) -> list[tuple[str, pd.DataFrame]]:
    """Split one currency's rows where quotes pause for more than ``max_gap_days`` calendar days, so that no return is
    measured across the pause: segments are named CUR, CUR-2, CUR-3, ..."""
    g = g.sort_values("date")
    seg = (g["date"].diff().dt.days > max_gap_days).cumsum().to_numpy()
    return [(cur if k == 0 else f"{cur}-{k + 1}", g[seg == k]) for k in range(int(seg.max()) + 1 if len(g) else 0)]


def build(raw_dir: Path, start: str = "2000-01-01", end: str | None = None, top: int = 100, min_days: int = 780,
          region: str = "world_fx") -> dict:
    paths = sorted(Path(raw_dir).glob("usd_*.json"))
    if not paths:
        raise FileNotFoundError(f"no usd_YYYY.json files under {raw_dir}")
    rates = read_rates(paths)
    frames, dropped = [], 0
    for cur, g in rates.groupby("currency"):
        for name, seg in split_gaps(g, cur):
            df, nd = world.clean_price_frame(currency_frame(seg), name)
            dropped += nd
            frames.append(df)
    last = rates["date"].max()
    ended = sorted(f["symbol"].iat[0] for f in frames if f["date"].max() < last - pd.Timedelta(days=10))
    note = ("ECB euro reference rates via api.frankfurter.dev, re-based to USD; price = USD per unit of the currency "
            "(long = long that currency vs USD). Reference rates, not tradeable quotes; spot only, no carry. Daily "
            "closes only: open = same-day close (fills a full day after the signal), high/low = max/min of previous "
            f"and current close, flat traded value. Currencies the ECB stopped quoting are kept ({len(ended)} ended).")
    d = world.build_from_frames(frames, pd.DataFrame(columns=["symbol", "sector", "country"]), start, end, top,
                                min_days, 252, region, note, files=len(paths), dropped=dropped)
    kept = set(d["prices"]["symbol"].unique())
    d["_info"].update({"currencies_seen": len(frames), "currencies_ended": ended,
                       "ended_in_pool": sorted(kept & set(ended)), "ohlc": "open=close, high/low=prev/cur close"})
    d["source"]["checks"] = [json.dumps(d["_info"], default=str)]
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ce.data.world_fx")
    ap.add_argument("raw_dir")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--source", default="world_fx")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--min-days", type=int, default=780)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.download:
        download(Path(a.raw_dir), last=a.end)
    from ce.data import store

    d = build(Path(a.raw_dir), start=a.start, end=a.end, min_days=a.min_days, region=a.source)
    info = d.pop("_info")
    store.save(d, a.source)
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
