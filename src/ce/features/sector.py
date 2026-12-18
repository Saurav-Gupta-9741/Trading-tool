"""Peer-group (sector) relative strength and market breadth (settings ``sector_features`` and ``breadth_features``).

Why: a stock's move is part market, part industry, part its own. Research on industry momentum (Moskowitz and
Grinblatt, 1999) finds that strong industries keep leading for a while, and that a stock's lead over its own industry
is a cleaner signal than its lead over the whole market. Breadth (how many stocks join a move) is a standard read of
the market's health that the index level alone misses.

Peer groups, not a fixed sector list. The India sector map is today's Nifty 100: whether a 2015 stock has a sector at
all tells the model it later made the index, which is information from the future. So by default each stock's peers
are learned from data known at the time: every ``peer_every`` trading days (a grid counted from the first date, so
truncating the data never moves it), the ``peer_pool`` most traded stocks over the last ``liquidity_window`` days are
compared on their daily returns net of the index over the last ``peer_lookback`` days, and each stock's peers are its
``peer_k`` most correlated names. Those peers are used from that day's close until the next refresh. With
``peer_source="map"`` the static ``meta`` sector is used instead (only sound where that map holds no future facts).

Features (w in ``sector_windows``):

- ``sec_rel_w``: the stock's w-day log return minus its peers' median,
- ``sec_mom_w_xr``: the peers' median w-day return, ranked across stocks that day (the group's own momentum rank),
- ``sec_in_rank_w``: the stock's rank within its peer group (0 = weakest, 1 = strongest).

Breadth, over the ``breadth_pool`` most traded stocks each day (same value for every stock on a date):

- ``br_above_m``: share above their own m-day average (m in ``breadth_ma``),
- ``br_ad``: mean of (advancers - decliners) / (advancers + decliners) over ``breadth_ad_window`` days,
- ``br_disp``: cross-sectional spread (SD) of ``breadth_disp_window``-day returns.

Every value at (stock, t) uses closes up to t only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def sector_feature_names(windows=(20, 60)) -> list[str]:
    out = []
    for w in windows:
        out += [f"sec_rel_{w}", f"sec_mom_{w}_xr", f"sec_in_rank_{w}"]
    return out


def breadth_feature_names(mas=(50, 200)) -> list[str]:
    return [f"br_above_{m}" for m in mas] + ["br_ad", "br_disp"]


def _pivots(f: pd.DataFrame, volume: pd.DataFrame | None):
    lc = f.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
    lc = np.log(lc.astype(float))
    if volume is not None:
        v = volume.pivot_table(index="date", columns="symbol", values="volume", aggfunc="last")
        v = v.reindex(index=lc.index, columns=lc.columns)
        tv = np.exp(lc) * v
    else:
        tv = pd.DataFrame(1.0, index=lc.index, columns=lc.columns).where(lc.notna())
    return lc, tv


def _liquidity(tv: pd.DataFrame, window: int) -> pd.DataFrame:
    return tv.rolling(window, min_periods=max(5, window // 2)).mean()


def peer_groups(lc: pd.DataFrame, liq: pd.DataFrame, idx_lc: pd.Series | None, every: int, pool: int,
                lookback: int, k: int):
    """Yield (row_start, row_end, pool_cols, peers) per refresh: peers[i] are column positions (in lc) of the k most
    correlated stocks with pool_cols[i], using residual daily returns over rows [start - lookback + 1, start]."""
    r = lc.diff()
    if idx_lc is not None:
        ir = idx_lc.reindex(lc.index).diff()
        r = r.sub(ir, axis=0)
    R = r.to_numpy(float)
    L = liq.to_numpy(float)
    n = len(lc)
    starts = list(range(lookback, n, every))
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        win = R[s - lookback + 1: s + 1]
        cover = np.isfinite(win).mean(0)
        liq_s = np.where(np.isfinite(L[s]) & (cover >= 0.9), L[s], -np.inf)
        cand = np.where(np.isfinite(liq_s))[0]
        if len(cand) <= k:
            continue
        cols = cand[np.argsort(-liq_s[cand], kind="stable")[:pool]]
        X = np.nan_to_num(win[:, cols], nan=0.0)
        X = X - X.mean(0)
        sd = X.std(0)
        ok = sd > 0
        cols, X, sd = cols[ok], X[:, ok], sd[ok]
        if len(cols) <= k:
            continue
        C = (X.T @ X) / len(X) / np.outer(sd, sd)
        np.fill_diagonal(C, -np.inf)
        top = np.argsort(-C, axis=1, kind="stable")[:, :k]
        yield s, e, cols, cols[top]


def add_sector_features(f: pd.DataFrame, prices: pd.DataFrame | None = None, meta: pd.DataFrame | None = None,
                        windows=(20, 60), peer_source: str = "peers", peer_k: int = 10, peer_lookback: int = 250,
                        peer_every: int = 20, peer_pool: int = 200, liquidity_window: int = 60,
                        min_group: int = 3) -> pd.DataFrame:
    """``f`` is the feature frame (needs date, symbol, close; idx_close if present). ``prices`` supplies volume for
    the liquidity ranking (equal weight when absent)."""
    names = sector_feature_names(windows)
    lc, tv = _pivots(f, prices[["date", "symbol", "volume"]] if prices is not None and "volume" in prices else None)
    rets = {w: lc.diff(w) for w in windows}
    out = {c: np.full(lc.shape, np.nan) for c in names}
    if peer_source == "map":
        if meta is None or "sector" not in meta:
            return f.assign(**{c: np.nan for c in names})
        sec = meta.drop_duplicates("symbol").set_index("symbol")["sector"].reindex(lc.columns).fillna("UNKNOWN")
        for w in windows:
            R = rets[w]
            med = np.full(lc.shape, np.nan)
            inr = np.full(lc.shape, np.nan)
            for s_name, cols in sec.groupby(sec).groups.items():
                if s_name == "UNKNOWN":
                    continue
                pos = lc.columns.get_indexer(cols)
                sub = R.iloc[:, pos]
                cnt = sub.notna().sum(axis=1).to_numpy()
                m = sub.median(axis=1).to_numpy().copy()
                m[cnt < min_group] = np.nan
                med[:, pos] = m[:, None]
                rk = sub.rank(axis=1, pct=True).to_numpy().copy()
                rk[cnt < min_group] = np.nan
                inr[:, pos] = rk
            med = np.where(np.isfinite(R.to_numpy()), med, np.nan)
            out[f"sec_rel_{w}"] = R.to_numpy() - med
            out[f"sec_mom_{w}_xr"] = med
            out[f"sec_in_rank_{w}"] = inr
    else:
        idx = None
        if "idx_close" in f:
            idx = np.log(f.drop_duplicates("date").set_index("date")["idx_close"].astype(float)).sort_index()
        liq = _liquidity(tv, liquidity_window)
        Rw = {w: rets[w].to_numpy(float) for w in windows}
        for s, e, cols, peers in peer_groups(lc, liq, idx, peer_every, peer_pool, peer_lookback, peer_k):
            for w in windows:
                own = Rw[w][s:e][:, cols]                    # (days, pool)
                pr = Rw[w][s:e][:, peers]                    # (days, pool, k)
                cnt = np.isfinite(pr).sum(2)
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(pr, axis=2)
                    below = (pr < own[:, :, None]).sum(2) + 0.5 * (pr == own[:, :, None]).sum(2)
                    rk = below / np.maximum(cnt, 1)
                bad = (cnt < min_group) | ~np.isfinite(own)
                med[bad] = np.nan
                rk[bad] = np.nan
                out[f"sec_rel_{w}"][s:e, cols] = own - med
                out[f"sec_mom_{w}_xr"][s:e, cols] = med
                out[f"sec_in_rank_{w}"][s:e, cols] = rk
    f = f.drop(columns=[c for c in names if c in f]).copy()
    di = lc.index.get_indexer(f["date"])
    si = lc.columns.get_indexer(f["symbol"])
    for c in names:
        arr = out[c]
        if c.endswith("_xr"):                                # the group's momentum, ranked across stocks that day
            arr = pd.DataFrame(arr, index=lc.index, columns=lc.columns).rank(axis=1, pct=True).to_numpy()
        f[c] = arr[di, si]
    return f


def add_breadth_features(f: pd.DataFrame, prices: pd.DataFrame | None = None, mas=(50, 200), ad_window: int = 20,
                         disp_window: int = 20, pool: int = 300, liquidity_window: int = 60,
                         min_names: int = 10) -> pd.DataFrame:
    names = breadth_feature_names(mas)
    lc, tv = _pivots(f, prices[["date", "symbol", "volume"]] if prices is not None and "volume" in prices else None)
    liq = _liquidity(tv, liquidity_window)
    rk = liq.rank(axis=1, ascending=False, method="first")
    in_pool = (rk <= pool) & lc.notna()
    b = pd.DataFrame(index=lc.index)
    px = np.exp(lc)
    for m in mas:
        ma = px.rolling(m, min_periods=int(0.9 * m)).mean()
        valid = in_pool & ma.notna()
        above = ((px > ma) & valid).sum(axis=1)
        n = valid.sum(axis=1)
        b[f"br_above_{m}"] = (above / n).where(n >= min_names)
    d1 = lc.diff()
    v1 = in_pool & d1.notna()
    adv = ((d1 > 0) & v1).sum(axis=1)
    dec = ((d1 < 0) & v1).sum(axis=1)
    net = ((adv - dec) / (adv + dec)).where((adv + dec) >= min_names)
    b["br_ad"] = net.rolling(ad_window, min_periods=ad_window).mean()
    rw = lc.diff(disp_window).where(in_pool)
    b["br_disp"] = rw.std(axis=1).where(rw.notna().sum(axis=1) >= min_names)
    f = f.drop(columns=[c for c in names if c in f]).copy()
    di = b.index.get_indexer(f["date"])
    for c in names:
        f[c] = b[c].to_numpy()[di]
    return f
