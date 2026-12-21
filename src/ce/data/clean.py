"""Cleaning: corporate-action adjustment, data checks, point-in-time universe."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]
COMMON_RATIOS = np.array([1.5, 2.0, 3.0, 4.0, 5.0, 10.0])  # splits and bonuses (1:1 bonus = 2.0, 1:2 bonus = 1.5)


def detect_corporate_actions(prices: pd.DataFrame, tol: float = 0.04, tight_tol: float = 0.025,
                             max_value_jump: float = 2.0, max_day_value: float = 1.5,
                             min_value_ratio: float = 2.0) -> pd.DataFrame:
    """Find overnight drops whose size matches a common split/bonus ratio AND whose volume jumps the same way.

    Used when no official corporate-action file is available. A match needs both price and lasting volume evidence
    so a real crash is not mistaken for a split. A fall of about one third with volume that stays about 1.5x higher
    for two weeks still looks exactly like a 2:3 bonus; only an official record (or NSE's PREV_CLOSE, see
    bhav_mirror) can tell those apart.
    """
    from ce.features.xsrank import StockBlocks
    cols = ["symbol", "date", "open", "close", "volume"]
    if not len(prices):
        return pd.DataFrame(columns=["symbol", "ex_date", "ratio", "kind"])
    # stock by stock (in order of first appearance by date, as a groupby over the date-sorted rows), each by date;
    # all stocks at once with windows that restart at each stock's first row
    p = prices[cols].sort_values("date")
    codes = pd.factorize(p["symbol"])[0]
    p = p.iloc[np.argsort(codes, kind="stable")].reset_index(drop=True)
    b = StockBlocks(p["symbol"])
    rb = StockBlocks(p["symbol"].to_numpy()[::-1])

    def back(x, w):            # trailing median of w rows (at least 5), as of the row before
        return b.rolling(x, w, 5).median().to_numpy()

    def ahead(x, w):           # median of this row and the next w-1 (at least 3 / 5), the window read backwards
        return rb.rolling(np.asarray(x, float)[::-1], w, 3 if w == 10 else 5).median().to_numpy()[::-1]

    close, open_, vol = (p[k].to_numpy(float) for k in ("close", "open", "volume"))
    with np.errstate(divide="ignore", invalid="ignore"):
        pc = b.shift(close, 1)
        ratio = pc / open_
        # After a real split the share count, and so the daily volume, stays higher by the ratio for good. A crash
        # brings a volume spike that fades. So compare the median volume of the ex-date and the 9 days after it
        # (a split is public on its ex-date, so this is cleaning, not look-ahead) with the 20 days before.
        before = b.shift(back(vol, 20), 1)
        vratio = ahead(vol, 10) / before
        # Second test, for share-count changes whose volume barely moved (Reliance's 1:1 bonus, Oct 2024: volume
        # +30%, traded value -40%): the open lands within ``tight_tol`` of an exact ratio, the price then holds
        # there for 20 sessions, and traded value shows no panic. A crash brings heavy selling (traded value up)
        # and seldom lands on an exact ratio.
        tv = close * vol
        tv_base = b.shift(back(tv, 20), 1)
        tv_ratio = ahead(tv, 10) / tv_base
        hold = ahead(close, 20) / open_
        # The price must also have been steady before the jump (a one-day misprint is not), and the ex-date itself
        # must show no panic selling (a crash day trades far more value than usual; a split day does not).
        pre = pc / b.shift(back(close, 20), 2)
        day_tv = tv / tv_base
    sym, date = p["symbol"].to_numpy(), p["date"]
    out = []
    for j in np.flatnonzero(ratio > 1.4):
        near = COMMON_RATIOS[np.argmin(np.abs(COMMON_RATIOS - ratio[j]))]
        by_volume = abs(ratio[j] / near - 1) < tol and near * 0.7 < vratio[j] < near * 1.7
        # Only for ratios of 2 or more: a one-third fall is a plausible crash, a one-day halving with calm
        # trading almost never is.
        by_value = (near >= min_value_ratio and abs(ratio[j] / near - 1) < tight_tol and 0.8 < hold[j] < 1.25
                    and 0.25 < tv_ratio[j] < max_value_jump and 0.8 < pre[j] < 1.25
                    and day_tv[j] < max_day_value)
        if by_volume or by_value:
            out.append({"symbol": sym[j], "ex_date": date.iloc[j], "ratio": float(near),
                        "kind": "detected" if by_volume else "detected_value"})
    return pd.DataFrame(out, columns=["symbol", "ex_date", "ratio", "kind"])


def adjust_for_actions(prices: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust prices (divide) and volumes (multiply) before each ex-date. Prices after the ex-date are untouched,
    so today's price always matches what a broker shows today."""
    df = prices.copy()
    if actions is None or actions.empty:
        return df
    if (all(df[c].dtype == np.float64 for c in PRICE_COLS + ["volume"])
            and pd.api.types.is_datetime64_any_dtype(df["date"])
            and pd.api.types.is_datetime64_any_dtype(actions["ex_date"])):
        # same divisions, in the same order, on each stock's own rows held as arrays (no full-frame mask and no
        # column copy per action)
        arr = {c: df[c].to_numpy(dtype=float, copy=True) for c in PRICE_COLS + ["volume"]}
        rows = df.groupby("symbol", sort=False).indices
        dates = df["date"].to_numpy()
        for sym, ex, r in zip(actions["symbol"], actions["ex_date"], actions["ratio"]):
            ix = rows.get(sym)
            if ix is None:
                continue
            ix = ix[dates[ix] < np.datetime64(ex)] if pd.notna(ex) else ix[:0]
            for c in PRICE_COLS:
                arr[c][ix] = arr[c][ix] / r
            arr["volume"][ix] = arr["volume"][ix] * r
        for c, v in arr.items():
            df[c] = v
        if "traded_value" in df:
            df["traded_value"] = df["close"] * df["volume"]
        return df
    for a in actions.itertuples():
        m = (df["symbol"] == a.symbol) & (df["date"] < a.ex_date)
        df.loc[m, PRICE_COLS] = df.loc[m, PRICE_COLS] / a.ratio
        df.loc[m, "volume"] = df.loc[m, "volume"] * a.ratio
    if "traded_value" in df:
        df["traded_value"] = df["close"] * df["volume"]
    return df


@dataclass
class DataCheckReport:
    rows: int = 0
    symbols: int = 0
    issues: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(v == 0 for k, v in self.issues.items() if k in {"duplicates", "nonpositive", "ohlc_inconsistent",
                                                                    "unexplained_gaps"})


def check_prices(df: pd.DataFrame, gap_limit: float = 0.35) -> DataCheckReport:
    rep = DataCheckReport(rows=len(df), symbols=df["symbol"].nunique())
    rep.issues["duplicates"] = int(df.duplicated(["date", "symbol"]).sum())
    rep.issues["nonpositive"] = int((df[PRICE_COLS] <= 0).any(axis=1).sum())
    lo_bad = df["low"] > df[["open", "close"]].min(axis=1) * (1 + 1e-9)
    hi_bad = df["high"] < df[["open", "close"]].max(axis=1) * (1 - 1e-9)
    rep.issues["ohlc_inconsistent"] = int((lo_bad | hi_bad).sum())
    s = df.sort_values(["symbol", "date"])
    gap = np.log(s["open"] / s.groupby("symbol")["close"].shift(1)).abs()
    rep.issues["unexplained_gaps"] = int((gap > gap_limit).sum())
    rep.issues["missing_volume"] = int(df["volume"].isna().sum())
    return rep


def clean_prices(raw: pd.DataFrame, actions: pd.DataFrame | None = None,
                 detect: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, DataCheckReport]:
    """Adjust for ``actions`` plus, with ``detect``, any split the price-and-volume detector finds that they miss
    (``detect=False`` when the caller has already decided where that detector may be trusted, see bhav_mirror)."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])           # convert first: the same day as text and as a date is one day
    df = df.drop_duplicates(["date", "symbol"], keep="last")
    detected = detect_corporate_actions(df) if detect else pd.DataFrame(columns=["symbol", "ex_date", "ratio", "kind"])
    if actions is not None and not actions.empty:
        acts = actions.copy()
        acts["ex_date"] = pd.to_datetime(acts["ex_date"])
        # keep detections that the official file missed
        key = set(zip(acts["symbol"], acts["ex_date"]))
        extra = detected[[(s, d) not in key for s, d in zip(detected["symbol"], detected["ex_date"])]]
        acts = pd.concat([acts, extra], ignore_index=True)
    else:
        acts = detected
    if acts is not None and len(acts):   # a record listed twice must not divide history twice
        acts = acts.drop_duplicates([c for c in ("symbol", "ex_date", "ratio") if c in acts.columns])
    df = adjust_for_actions(df, acts)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df, acts, check_prices(df)


def point_in_time_universe(prices: pd.DataFrame, size: int, window: int, min_history: int,
                           members: pd.DataFrame | None = None) -> pd.DataFrame:
    """For each date, the top-`size` symbols by trailing mean traded value, using data up to and including that date.

    Avoids survivorship bias: a stock that later crashed or was delisted is in the universe while it was liquid.
    ``members`` (date, symbol snapshots, see ce.data.members): only that day's index members are ranked, so a stock
    that joined the index later is outside the universe until it joined.
    Returns long frame (date, symbol, in_universe).
    """
    df = prices[["date", "symbol", "traded_value"]].sort_values(["symbol", "date"]).copy()
    from ce.features.xsrank import StockBlocks
    b = StockBlocks(df["symbol"])           # rows are sorted by (symbol, date): per-stock windows in one pass
    df["liq"] = b.rolling(df["traded_value"], window).mean().to_numpy()
    df["age"] = b.pos + 1
    df.loc[df["age"] < min_history, "liq"] = np.nan
    if members is not None:
        from ce.data.members import member_mask
        df.loc[~member_mask(df, members), "liq"] = np.nan
    df["rank"] = df.groupby("date")["liq"].rank(ascending=False, method="first")
    df["in_universe"] = df["rank"] <= size
    return df[["date", "symbol", "in_universe"]]
