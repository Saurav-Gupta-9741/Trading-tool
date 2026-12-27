"""The fast (vectorised) panel code gives exactly the numbers of the original stock-by-stock code.

Each ``_ref_*`` function below is a frozen copy of the slower implementation it replaced (row-by-row triple-barrier
labels, per-stock pandas features and windows, groupby ranks, per-call path sampling). The tests compare the two on a
small synthetic market, with circuit locks, delisted stocks, missing volume and ties thrown in, and require identical
values (not just close ones). The last test checks that a backtest run on universe-only rows (how ``run`` builds its
panel) matches a run on the full panel.
"""
from __future__ import annotations

import zlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ce.backtest import engine
from ce.backtest.engine import PathCache, build_panel, drop_bad_windows
from ce.config import SETTINGS
from ce.data.clean import COMMON_RATIOS, point_in_time_universe
from ce.features.technical import build_features
from ce.features.xsrank import DateRanker, StockBlocks
from ce.labels.triple_barrier import _lock_arrays, label_panel, triple_barrier


# ---------------------------------------------------------------------------------------------- frozen references

def _ref_one(o, h, l, c, a, horizon, up_k, dn_k, cost, ended=False, lk=None, nxt=None):
    n = len(c)
    out = np.full((n, 6), np.nan)
    for t in range((n - 1) if ended else (n - horizon)):
        if not np.isfinite(a[t]) or a[t] <= 0:
            continue
        if lk is not None and lk[t + 1]:
            continue
        hz = min(horizon, n - 1 - t)
        entry = o[t + 1]
        up, dn = entry + up_k * a[t], entry - dn_k * a[t]
        lab, ex, k_hit = 0.0, np.nan, hz
        for k in range(1, hz + 1):
            j = t + k
            if k > 1 and o[j] <= dn:
                ex, k_hit = o[j], k
                break
            if k > 1 and o[j] >= up:
                lab, ex, k_hit = 1.0, o[j], k
                break
            if l[j] <= dn:
                ex, k_hit = dn, k
                break
            if h[j] >= up:
                lab, ex, k_hit = 1.0, up, k
                break
        if np.isnan(ex):
            ex = c[t + hz]
            lab = 0.0
        if lk is not None and lk[t + k_hit]:
            m = nxt[t + k_hit]
            if m >= 0:
                ex, k_hit = o[m], m - t
            elif ended:
                ex, k_hit = c[n - 1], n - 1 - t
            else:
                continue
        ret = ex * (1 - cost / 2) / entry - 1 - cost / 2
        r_mult = (ex * (1 - cost / 2) - entry * (1 + cost / 2)) / (dn_k * a[t])
        out[t] = (lab, k_hit, entry, ex, ret, r_mult)
    return out


def _ref_triple_barrier(prices, atr_series, horizon, target_atr, stop_atr, cost, ended, lock_frac):
    o, h, l, c = (prices[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    lk, nxt = _lock_arrays(o, h, l, c, lock_frac) if lock_frac is not None else (None, None)
    res = _ref_one(o, h, l, c, atr_series.to_numpy(float), horizon, target_atr, stop_atr, cost, ended, lk, nxt)
    dates = prices["date"].to_numpy()
    df = pd.DataFrame(res, columns=["label", "hold_days", "entry", "exit", "ret_net", "r_mult"], index=prices.index)
    idx = np.arange(len(prices))
    exit_idx = np.where(np.isfinite(res[:, 1]), idx + np.nan_to_num(res[:, 1]).astype(int), -1)
    df["exit_date"] = pd.NaT
    ok = exit_idx >= 0
    df.loc[ok, "exit_date"] = dates[exit_idx[ok]]
    end_idx = np.minimum(idx + horizon, len(prices) - 1)
    if lock_frac is not None:
        end_idx = np.maximum(end_idx, exit_idx)
    df["label_end"] = dates[end_idx]
    df.loc[~ok, "label_end"] = pd.NaT
    fwd = np.full(len(prices), np.nan)
    if len(prices) > horizon:
        fwd[: len(prices) - horizon] = np.log(c[horizon:] / o[1: len(prices) - horizon + 1])
    if ended and len(prices) > 1:
        tail = np.arange(max(len(prices) - horizon, 0), len(prices) - 1)
        fwd[tail] = np.log(c[-1] / o[tail + 1])
    df["fwd_ret"] = np.where(ok, fwd, np.nan)
    df["entry_date"] = pd.NaT
    df.loc[ok, "entry_date"] = dates[np.minimum(idx[ok] + 1, len(prices) - 1)]
    return df


def _ref_label_panel(prices, feats, horizon, target_atr, stop_atr, cost, lock_frac=None):
    out = []
    fa = feats.set_index(["symbol", "date"])["atr"]
    tdays = pd.DatetimeIndex(sorted(prices["date"].unique()))
    gone_before = tdays[-horizon - 1] if len(tdays) > horizon else tdays[0]
    for sym, g in prices.sort_values("date").groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        a = fa.reindex(pd.MultiIndex.from_arrays([g["symbol"], g["date"]])).to_numpy()
        ended = bool(len(g)) and g["date"].iloc[-1] < gone_before
        lab = _ref_triple_barrier(g, pd.Series(a), horizon, target_atr, stop_atr, cost, ended, lock_frac)
        if ended:  # cut-short rows end when the end is known: more than a horizon of market days past the last bar
            known = tdays[min(tdays.searchsorted(g["date"].iloc[-1]) + horizon + 1, len(tdays) - 1)]
            tail = (np.arange(len(g)) + horizon >= len(g)) & lab["label_end"].notna().to_numpy()
            lab.loc[tail, "label_end"] = np.maximum(lab.loc[tail, "label_end"], known)
        lab["symbol"], lab["date"] = sym, g["date"].values
        out.append(lab)
    return pd.concat(out, ignore_index=True)


def _ref_atr(df, n):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _ref_rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _ref_stock_features(g, atr_window=14):
    g = g.sort_values("date").copy()
    lc = np.log(g["close"])
    r1 = lc.diff()
    f = pd.DataFrame({"date": g["date"].values, "symbol": g["symbol"].values}, index=g.index)
    for k in (1, 5, 20, 60, 120):
        f[f"ret_{k}"] = lc.diff(k)
    f["vol_20"] = r1.rolling(20, min_periods=20).std()
    f["vol_ratio"] = f["vol_20"] / r1.rolling(120, min_periods=120).std()
    a = _ref_atr(g, atr_window)
    f["atr"] = a
    f["atr_pct"] = a / g["close"]
    f["rsi_14"] = _ref_rsi(g["close"])
    f["dist_ma50"] = g["close"] / g["close"].rolling(50, min_periods=50).mean() - 1
    f["dist_ma200"] = g["close"] / g["close"].rolling(200, min_periods=200).mean() - 1
    f["dist_hi252"] = g["close"] / g["high"].rolling(252, min_periods=252).max() - 1
    lv = np.log(g["volume"].clip(lower=1))
    f["volume_z"] = (lv - lv.rolling(60, min_periods=60).mean()) / lv.rolling(60, min_periods=60).std()
    if "delivery_pct" in g and g["delivery_pct"].notna().any():
        d = g["delivery_pct"]
        f["deliv_z"] = (d - d.rolling(60, min_periods=60).mean()) / d.rolling(60, min_periods=60).std()
    else:
        f["deliv_z"] = np.nan
    f["gap_1"] = np.log(g["open"] / g["close"].shift(1))
    f["close"] = g["close"].values
    return f


def _ref_build_features(prices, index, macro, sectors, meta, atr_window=14):
    from ce.features.relative import RANKED
    from ce.features.technical import market_features
    f = pd.concat([_ref_stock_features(g, atr_window) for _, g in prices.groupby("symbol", sort=False)],
                  ignore_index=True)
    f = f.merge(market_features(index, macro), on="date", how="left")
    f["rs_index_20"] = f["ret_20"] - f["idx_ret_20"]
    f["rs_index_60"] = f["ret_60"] - f["idx_ret_60"]
    f["sector"] = "UNKNOWN"
    f["rs_sector_60"] = np.nan
    if meta is not None and "sector" in meta:
        f = f.drop(columns="sector").merge(meta[["symbol", "sector"]], on="symbol", how="left")
        f["sector"] = f["sector"].fillna("UNKNOWN")
        if sectors is not None:
            s = sectors.sort_values("date").set_index("date")
            s60 = np.log(s).diff(60).reset_index().melt(id_vars="date", var_name="sector", value_name="sec_ret_60")
            f = f.merge(s60, on=["date", "sector"], how="left")
            f["rs_sector_60"] = f["ret_60"] - f["sec_ret_60"]
            f = f.drop(columns="sec_ret_60")
    f["xs_rank_20"] = f.groupby("date")["ret_20"].rank(pct=True)
    f["xs_rank_60"] = f.groupby("date")["ret_60"].rank(pct=True)
    df = f.copy()
    for k in (1, 5):
        df[f"res_{k}"] = df[f"ret_{k}"] - df[f"idx_ret_{k}"]
    g = np.log(df["close"].astype(float)).groupby(df["symbol"])
    df["mom_12_1"] = g.shift(21) - g.shift(252)
    by = df.groupby("date")
    for c in RANKED:
        if c in df:
            df[f"{c}_xr"] = by[c].rank(pct=True)
    for c in ("mom_12_1", "res_1", "res_5"):
        df[f"{c}_rank"] = by[c].rank(pct=True)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def _ref_drop_bad_windows(prices, labs, horizon, max_gap, atr_window=0, revert_days=5, revert_share=0.7,
                          min_volume_mult=1.5):
    has_vol = "volume" in prices
    cols = ["symbol", "date", "open", "close"] + (["volume"] if has_vol else [])
    p = prices[cols].sort_values(["symbol", "date"]).reset_index(drop=True)
    by = p.groupby("symbol")
    pc = by["close"].shift(1)
    jump = np.log(p["open"] / pc)
    big = (jump.abs() > max_gap).to_numpy()
    if has_vol:
        tv = p["close"] * p["volume"]
        base_v = by["volume"].transform(lambda v: v.rolling(20, min_periods=5).median().shift(1))
        base_tv = tv.groupby(p["symbol"]).transform(lambda v: v.rolling(20, min_periods=5).median().shift(1))
        split_like = (np.abs(np.abs(jump.to_numpy())[:, None] - np.log(COMMON_RATIOS)[None, :]) < 0.05).any(1)
        vm = p["volume"] / base_v
        both = pd.Series(np.minimum(vm, tv / base_tv), index=p.index)
        vm2 = np.fmax(vm.to_numpy(), vm.groupby(p["symbol"]).shift(-1).to_numpy())
        both2 = np.fmax(both.to_numpy(), both.groupby(p["symbol"]).shift(-1).to_numpy())
        react = np.where(split_like, both2, vm2)
    sym = p["symbol"].to_numpy()
    close = p["close"].to_numpy(float)
    day = (p["date"].to_numpy("datetime64[D]").astype("int64")).astype(float)
    gap = np.zeros(len(p), bool)
    known = np.full(len(p), np.inf)
    for j in np.flatnonzero(big):
        g, prev = jump.iat[j], pc.iat[j]
        k = j
        while k + 1 < len(p) and k + 1 < j + revert_days and sym[k + 1] == sym[j]:
            k += 1
        kept = np.log(close[j:k + 1] / prev) / g
        reverted = bool((kept <= 1 - revert_share).any())
        quiet = not has_vol or not (react[j] >= min_volume_mult)
        gap[j] = reverted or quiet
        if gap[j]:
            last = k
            if has_vol and k == j and j + 1 < len(p) and sym[j + 1] == sym[j]:
                last = j + 1
            known[j] = day[last]
    s_known = pd.Series(np.where(gap, known, np.inf))
    grp = p["symbol"]
    fwd = (s_known[::-1].groupby(grp[::-1]).rolling(horizon, min_periods=1).min()
           .reset_index(level=0, drop=True).sort_index())
    when = fwd.groupby(grp).shift(-1).fillna(np.inf).to_numpy()
    if atr_window:
        back = s_known.groupby(grp).rolling(atr_window, min_periods=1).min().reset_index(level=0, drop=True)
        when = np.minimum(when, back.sort_index().fillna(np.inf).to_numpy())
    idx = pd.MultiIndex.from_frame(p[["symbol", "date"]])
    when = pd.Series(when, index=idx).reindex(pd.MultiIndex.from_frame(labs[["symbol", "date"]])).to_numpy()
    bad = np.isfinite(when)
    out = labs.copy()
    out["bad_window"] = bad
    out["bad_known"] = pd.to_datetime(np.where(bad, when, np.nan), unit="D")
    return out


def _ref_universe(prices, size, window, min_history):
    df = prices[["date", "symbol", "traded_value"]].sort_values(["symbol", "date"]).copy()
    g = df.groupby("symbol")["traded_value"]
    df["liq"] = g.transform(lambda s: s.rolling(window, min_periods=window).mean())
    df["age"] = df.groupby("symbol").cumcount() + 1
    df.loc[df["age"] < min_history, "liq"] = np.nan
    df["rank"] = df.groupby("date")["liq"].rank(ascending=False, method="first")
    df["in_universe"] = df["rank"] <= size
    return df[["date", "symbol", "in_universe"]]


def _ref_sample_paths(rel, n, horizon, rng, block=5, vol_scale=1.0):
    m = len(rel)
    nb = int(np.ceil(horizon / block))
    starts = rng.integers(0, max(m - block, 1), size=(n, nb))
    idx = (starts[..., None] + np.arange(block)).reshape(n, -1)[:, :horizon]
    bars = rel[np.clip(idx, 0, m - 1)]
    if vol_scale != 1.0:
        lb = np.log(bars)
        mu = lb[..., 3:4].mean()
        bars = np.exp((lb - mu) * vol_scale + mu)
    return bars


def _ref_barrier_from_entry(bars, up_mult, dn_mult):
    n, H, _ = bars.shape
    closes = np.cumprod(bars[:, :, 3], axis=1)
    prev = np.concatenate([np.ones((n, 1)), closes[:, :-1]], axis=1)
    o, h, l = bars[:, :, 0] * prev, bars[:, :, 1] * prev, bars[:, :, 2] * prev
    entry = o[:, 0]
    up, dn = (entry * up_mult)[:, None], (entry * dn_mult)[:, None]
    hit_dn = l <= dn
    hit_up = h >= up
    hit_dn[:, 1:] |= o[:, 1:] <= dn
    hit_up[:, 1:] |= o[:, 1:] >= up
    big = H + 1
    t_dn = np.where(hit_dn.any(1), hit_dn.argmax(1), big)
    t_up = np.where(hit_up.any(1), hit_up.argmax(1), big)
    return ((t_up < t_dn) & (t_up < big)).astype(float)


def _ref_path_check(o, h, l, c, atr_t, horizon, target_atr, stop_atr, decision, rng, n0=200, n_max=1000,
                    lookback=250):
    o, h, l, c = (np.asarray(x[-(lookback + 1):], float) for x in (o, h, l, c))
    if len(c) < 60 or not np.isfinite(atr_t):
        return np.nan, 0
    pc = c[:-1]
    rel = np.stack([o[1:] / pc, h[1:] / pc, l[1:] / pc, c[1:] / pc], axis=1)
    lr = np.log(rel[:, 3])
    recent, longer = lr[-20:].std(), lr.std()
    scale = float(np.clip(recent / longer, 0.5, 2.0)) if longer > 0 else 1.0
    hits, n = [], 0
    step = n0
    while n < n_max:
        bars = _ref_sample_paths(rel, step, horizon, rng, vol_scale=scale)
        entry = bars[:, 0, 0]
        up = 1 + target_atr * (atr_t / c[-1]) / entry
        dn = 1 - stop_atr * (atr_t / c[-1]) / entry
        hits.append(_ref_barrier_from_entry(bars, up, dn))
        n += step
        p = np.concatenate(hits).mean()
        se = np.sqrt(max(p * (1 - p), 1e-4) / n)
        if abs(p - decision) > 2 * se:
            break
        step = min(n0 * 2, n_max - n)
    return float(np.concatenate(hits).mean()), n


# ------------------------------------------------------------------------------------------------------ fixtures

@pytest.fixture(scope="module")
def market(small_market):
    """The small synthetic market with awkward cases mixed in: three stocks that stop trading early (delisted), a
    few circuit-locked days, ties in returns and a stock with no delivery data."""
    m = dict(small_market)
    p = m["prices"].copy()
    syms = sorted(p["symbol"].unique())
    dates = np.sort(p["date"].unique())
    for k, sym in enumerate(syms[:3]):                     # delisted at different points
        p = p[~((p["symbol"] == sym) & (p["date"] > dates[-(60 + 40 * k)]))]
    rng = np.random.default_rng(0)
    lock = rng.random(len(p)) < 0.01                       # nil range: a locked day
    for c in ("open", "high", "low"):
        p.loc[lock, c] = p.loc[lock, "close"]
    tie = rng.random(len(p)) < 0.02                        # repeated closes give tied returns and ranks
    p.loc[tie, "close"] = p.loc[tie, "open"]
    p.loc[tie, "high"] = p.loc[tie, ["high", "close"]].max(axis=1)
    p.loc[tie, "low"] = p.loc[tie, ["low", "close"]].min(axis=1)
    if "delivery_pct" in p:
        p.loc[p["symbol"] == syms[4], "delivery_pct"] = np.nan
    m["prices"] = p.sort_values(["symbol", "date"]).reset_index(drop=True)
    return m


S = replace(SETTINGS, universe_size=15, candidates_per_day=6, train_years_min=3)


def _features(m):
    return build_features(m["prices"], m["index"], m.get("macro"), m.get("sectors"), m.get("meta"), S.atr_window)


# --------------------------------------------------------------------------------------------------------- tests

def test_date_ranks_equal_pandas_groupby_rank():
    rng = np.random.default_rng(1)
    n = 20_000
    d = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 300, n), "D")
    v = rng.normal(size=n).round(1)                        # many ties
    v[rng.random(n) < 0.1] = np.nan
    v[rng.random(n) < 0.01] = np.inf
    v[rng.random(n) < 0.01] = -0.0
    df = pd.DataFrame({"date": d, "v": v})
    want = df.groupby("date")["v"].rank(pct=True).to_numpy()
    got = DateRanker(df["date"]).pct_rank(v)
    assert np.array_equal(want, got, equal_nan=True)


def test_stock_blocks_match_per_stock_pandas():
    rng = np.random.default_rng(2)
    sizes = [1, 3, 30, 250, 7]
    sym = np.repeat([f"S{i}" for i in range(len(sizes))], sizes)
    x = rng.normal(size=len(sym))
    x[rng.random(len(sym)) < 0.05] = np.nan
    b = StockBlocks(sym)
    s = pd.Series(x)
    g = s.groupby(sym)
    for k in (1, 2, 20, -1, -3):
        assert np.array_equal(b.shift(x, k), g.shift(k).to_numpy(), equal_nan=True)
    for w, mp in ((5, None), (20, 3), (60, None)):
        mp_ = w if mp is None else mp
        for fn in ("mean", "std", "median", "max", "min"):
            want = g.transform(lambda v: getattr(v.rolling(w, min_periods=mp_), fn)()).to_numpy()
            got = getattr(b.rolling(x, w, mp), fn)().to_numpy()
            assert np.array_equal(want, got, equal_nan=True), (w, mp, fn)


def test_features_equal_the_per_stock_reference(market):
    m = market
    want = _ref_build_features(m["prices"], m["index"], m.get("macro"), m.get("sectors"), m.get("meta"))
    got = _features(m)
    pd.testing.assert_frame_equal(want, got[want.columns], check_exact=True)


@pytest.mark.parametrize("lock_frac", [None, 1e-4])
def test_labels_equal_the_row_by_row_reference(market, lock_frac):
    p = market["prices"]
    f = _features(market)
    want = _ref_label_panel(p, f, S.horizon, S.target_atr, S.stop_atr, S.cost_round_trip, lock_frac)
    got = label_panel(p, f, S.horizon, S.target_atr, S.stop_atr, S.cost_round_trip,
                      lock_aware=lock_frac is not None, lock_frac=lock_frac)
    pd.testing.assert_frame_equal(want, got, check_exact=True)
    assert want["label"].notna().sum() > 1000
    one = p[p["symbol"] == p["symbol"].iloc[0]].reset_index(drop=True)
    a = pd.Series(f.loc[f["symbol"] == one["symbol"].iloc[0], "atr"].to_numpy())
    for ended in (False, True):
        pd.testing.assert_frame_equal(_ref_triple_barrier(one, a, 20, 2.0, 1.0, 0.004, ended, lock_frac),
                                      triple_barrier(one, a, 20, 2.0, 1.0, 0.004, ended, lock_frac), check_exact=True)


@pytest.mark.parametrize("atr_window,with_volume", [(14, True), (0, True), (14, False)])
def test_bad_windows_and_universe_equal_reference(market, atr_window, with_volume):
    p = market["prices"].copy()
    syms = sorted(p["symbol"].unique())
    # unexplained jumps: one that reverts, one that holds, one on the stock's last rows
    for sym, at, mult in ((syms[5], 400, 0.5), (syms[6], 500, 1.8), (syms[7], -2, 0.4)):
        ix = p.index[p["symbol"] == sym]
        j = ix[at]
        p.loc[j:ix[-1] if mult != 0.5 else j + 2, ["open", "high", "low", "close"]] *= mult
    if not with_volume:
        p = p.drop(columns="volume")
    labs = label_panel(market["prices"], _features(market), 20, 2.0, 1.0, 0.004)
    want = _ref_drop_bad_windows(p, labs, 20, 0.35, atr_window)
    got = drop_bad_windows(p, labs, 20, 0.35, atr_window)
    pd.testing.assert_frame_equal(want, got, check_exact=True)
    assert want["bad_window"].any()
    pr = market["prices"]
    pd.testing.assert_frame_equal(_ref_universe(pr, 10, 60, 260), point_in_time_universe(pr, 10, 60, 260),
                                  check_exact=True)


def test_path_cache_equals_per_call_path_check(market):
    p = market["prices"]
    pc = PathCache(p, S)
    rows = _features(market).dropna(subset=["atr"]).sample(150, random_state=0)
    first = p.groupby("symbol")["date"].min()
    early = pd.DataFrame({"symbol": first.index, "date": first.to_numpy() + pd.Timedelta(days=5), "atr": 1.0})
    for sym, date, atr_t in zip(pd.concat([rows["symbol"], early["symbol"]]), pd.concat([rows["date"], early["date"]]),
                                pd.concat([rows["atr"], early["atr"]])):
        g = p[p["symbol"] == sym].sort_values("date")
        i = int(g["date"].searchsorted(date, side="right"))
        rng = np.random.default_rng(zlib.crc32(f"{sym}|{date}".encode()))
        want, n = _ref_path_check(*(g[k].to_numpy(float)[:i] for k in ("open", "high", "low", "close")), atr_t,
                                  S.horizon, S.target_atr, S.stop_atr, 0.4, rng, S.paths_initial, S.paths_max)
        got = pc.prob(sym, date, atr_t, 0.4)
        assert (np.isnan(want) and np.isnan(got)) or want == got
    assert pc.paths_drawn > 0


def test_universe_only_panel_and_run_match_the_full_panel(market):
    full = build_panel(market, S)
    small = build_panel(market, S, universe_only=True)
    pd.testing.assert_frame_equal(full[full["in_universe"]].reset_index(drop=True), small, check_exact=True)
    a = engine.run(market, S, panel=full, max_folds=2)
    b = engine.run(market, S, max_folds=2)          # builds its own universe-only panel
    pd.testing.assert_frame_equal(a.oos, b.oos, check_exact=True)
    assert len(a.oos) > 0


def test_circuit_locks_per_stock_equal_the_wide_table_version(market):
    from ce.backtest.portfolio import _apply_circuit_locks_wide, apply_circuit_locks
    p = market["prices"].copy()
    syms = sorted(p["symbol"].unique())
    last = p.index[p["symbol"] == syms[8]][-6:]
    for c in ("open", "high", "low"):                      # locked into the end of the data: exit never fills
        p.loc[last, c] = p.loc[last, "close"]
    f = _features(market)
    lab = label_panel(p, f, 20, 2.0, 1.0, 0.004)
    sig = lab.dropna(subset=["label"]).sample(3000, random_state=0)
    stuck = lab[(lab["symbol"] == syms[8]) & lab["label"].notna()].tail(5).copy()
    stuck["exit_date"] = p.loc[last[2], "date"]           # exit day inside the final lock
    sig = pd.concat([sig, stuck])
    for frac in (1e-4, 0.02):
        want = _apply_circuit_locks_wide(sig.copy().reset_index(drop=True).assign(exit_delay_days=0,
                                                                                    exit_unfilled=False), p, frac)
        got = apply_circuit_locks(sig.copy(), p, frac)
        pd.testing.assert_frame_equal(want, got, check_exact=True)
        assert (got["exit_delay_days"] > 0).any() and got["exit_unfilled"].any()


def _ref_detect_corporate_actions(prices, tol=0.04, tight_tol=0.025, max_value_jump=2.0, max_day_value=1.5,
                                  min_value_ratio=2.0):
    out = []
    for sym, g in prices.sort_values("date").groupby("symbol", sort=False):
        pc = g["close"].shift(1)
        ratio = (pc / g["open"]).to_numpy()
        vol = g["volume"]
        before = vol.rolling(20, min_periods=5).median().shift(1)
        after = vol[::-1].rolling(10, min_periods=3).median()[::-1]
        vratio = (after / before).to_numpy()
        tv = g["close"] * vol
        tv_ratio = (tv[::-1].rolling(10, min_periods=3).median()[::-1]
                    / tv.rolling(20, min_periods=5).median().shift(1)).to_numpy()
        hold = (g["close"][::-1].rolling(20, min_periods=5).median()[::-1] / g["open"]).to_numpy()
        pre = (pc / g["close"].rolling(20, min_periods=5).median().shift(2)).to_numpy()
        day_tv = (tv / tv.rolling(20, min_periods=5).median().shift(1)).to_numpy()
        for j in np.where(ratio > 1.4)[0]:
            near = COMMON_RATIOS[np.argmin(np.abs(COMMON_RATIOS - ratio[j]))]
            by_volume = abs(ratio[j] / near - 1) < tol and near * 0.7 < vratio[j] < near * 1.7
            by_value = (near >= min_value_ratio and abs(ratio[j] / near - 1) < tight_tol and 0.8 < hold[j] < 1.25
                        and 0.25 < tv_ratio[j] < max_value_jump and 0.8 < pre[j] < 1.25
                        and day_tv[j] < max_day_value)
            if by_volume or by_value:
                out.append({"symbol": sym, "ex_date": g["date"].iloc[j], "ratio": float(near),
                            "kind": "detected" if by_volume else "detected_value"})
    return pd.DataFrame(out, columns=["symbol", "ex_date", "ratio", "kind"])


def _ref_adjust_for_actions(prices, actions):
    df = prices.copy()
    if actions is None or actions.empty:
        return df
    for a in actions.itertuples():
        m = (df["symbol"] == a.symbol) & (df["date"] < a.ex_date)
        df.loc[m, ["open", "high", "low", "close"]] = df.loc[m, ["open", "high", "low", "close"]] / a.ratio
        df.loc[m, "volume"] = df.loc[m, "volume"] * a.ratio
    if "traded_value" in df:
        df["traded_value"] = df["close"] * df["volume"]
    return df


def test_corporate_action_detection_and_adjustment_equal_reference():
    from ce.data.clean import adjust_for_actions, detect_corporate_actions
    from ce.data.synthetic import make_market
    raw = make_market(n_stocks=60, mode="null", seed=11, start="2014-01-01", end="2019-12-31")["prices"]
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.drop_duplicates(["date", "symbol"], keep="last").sample(frac=1.0, random_state=0)   # any row order
    want = _ref_detect_corporate_actions(raw)
    got = detect_corporate_actions(raw)
    pd.testing.assert_frame_equal(want, got, check_exact=True)
    assert len(want) > 0
    # two actions on one stock (applied in order) and one on a stock that is not there
    extra = pd.DataFrame({"symbol": [want["symbol"].iloc[0], "NOPE"], "ex_date": pd.to_datetime(["2016-03-01"] * 2),
                          "ratio": [1.5, 2.0], "kind": "x"})
    acts = pd.concat([want, extra], ignore_index=True)
    raw = raw.assign(volume=raw["volume"].astype(float), traded_value=raw["close"] * raw["volume"])
    pd.testing.assert_frame_equal(_ref_adjust_for_actions(raw, acts), adjust_for_actions(raw, acts), check_exact=True)


def test_live_scoring_paths_equal_the_per_candidate_reference(market):
    """score_candidates (live picks and live training) reads the path check from engine.PathCache; it must give
    the numbers the old per-candidate code gave: path_check on the stock's bars up to the decision date, same seed."""
    from ce.confidence.lookalike import LookalikeIndex
    from ce.learning.loop import score_candidates
    p = market["prices"]
    f = _features(market)
    rows = f.dropna(subset=["atr"]).sample(120, random_state=1)
    early = f.groupby("symbol").nth(5).head(3).assign(atr=1.0)      # too little history: NaN
    part = pd.concat([rows, early], ignore_index=True)
    part["p_primary"], part["candidate"] = 0.4, True
    part.loc[part.index[::7], "candidate"] = False
    class NoLookalikes(LookalikeIndex):             # the look-alike check is not what is compared here
        base = 0.4

        def query(self, q):
            return pd.DataFrame({"la_win": np.nan, "la_r": np.nan}, index=q.index)

    got = score_candidates(part, 0.4, NoLookalikes(), p, S)
    for i, (sy, d, a) in enumerate(zip(part["symbol"], part["date"], part["atr"])):
        g = p[(p["symbol"] == sy) & (p["date"] <= d)].sort_values("date")
        want = (_ref_path_check(*(g[k].to_numpy(float) for k in ("open", "high", "low", "close")), a, S.horizon,
                                S.target_atr, S.stop_atr, 0.4, np.random.default_rng(zlib.crc32(f"{sy}|{d}".encode())),
                                S.paths_initial, S.paths_max)[0] if part["candidate"].iat[i] else np.nan)
        v = got["p_paths"].iat[i]
        assert (np.isnan(want) and np.isnan(v)) or want == v
    assert got["p_paths"].notna().sum() > 90
