"""Real-history stress kit: score walk-forward out-of-sample predictions in known hard periods.

Input is the out-of-sample frame the backtest engine writes (one row per stock-day, with
`date`, `level` in {HIGH, LOW, NO TRADE}, `label` (1 = target hit first), `r_mult`, `prob`,
`candidate`, `vix_pct`, `idx_above_ma200`, `ret_1`, ...). Nothing else is loaded.

The research period ends on RESEARCH_END; everything after it is the locked holdout. Rows
decided after RESEARCH_END are dropped, and so are rows whose outcome window (`label_end`)
runs past it, so no price from the holdout reaches any number here.

Windows come in two kinds:
  * calendar windows: named episodes of Indian market stress, dated from memory (see notes);
  * data-defined windows: found from point-in-time columns in the frame itself (volatility
    percentile, market below its 200-day average, worst one-day equal-weight drops).
Choosing a window after the fact is fine for *evaluation*: it never feeds a prediction.

Research only, not investment advice.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ce.config import Settings

RESEARCH_START = pd.Timestamp("2015-06-22")
RESEARCH_END = pd.Timestamp("2025-11-04")
MIN_SIGNALS = 30          # below this a window says "too few to judge"
LEVELS = ("HIGH", "LOW")

# name -> (start, end, description). Dates are inclusive and from memory; where an edge is a
# judgement call it is marked "approx" in the comment.
CALENDAR_WINDOWS: dict[str, tuple[str, str, str]] = {
    # Yuan devaluation 11 Aug 2015, global "Black Monday" 24 Aug 2015; Nifty bottomed around the
    # 29 Feb 2016 budget. Edges approx (whole months).
    "china_commodity_2015_16": ("2015-08-01", "2016-02-29",
                                "China devaluation / commodity sell-off, Aug 2015 - Feb 2016"),
    # Announced the evening of 8 Nov 2016; first trading reaction 9 Nov. End approx (year end).
    "demonetisation_2016": ("2016-11-09", "2016-12-30", "Demonetisation shock, Nov - Dec 2016"),
    # IL&FS defaults surfaced late Aug / Sep 2018; DHFL crash 21 Sep 2018. Edges approx.
    "ilfs_nbfc_2018": ("2018-09-01", "2018-10-31", "IL&FS default and NBFC credit crisis, Sep - Oct 2018"),
    # Sell-off from ~20 Feb 2020; Nifty low 23-24 Mar 2020.
    "covid_crash_2020": ("2020-02-20", "2020-03-31", "COVID crash, 20 Feb - 31 Mar 2020"),
    "covid_rebound_2020": ("2020-04-01", "2020-12-31", "COVID rebound, Apr - Dec 2020"),
    # Fed hikes + Russia's invasion of Ukraine (24 Feb 2022); Nifty low ~17 Jun 2022.
    "rate_hikes_ukraine_2022": ("2022-01-03", "2022-06-30", "Rate hikes and Ukraine war drawdown, Jan - Jun 2022"),
    # Hindenburg report published 24 Jan 2023. End approx (Adani stocks kept falling into late Feb).
    "adani_hindenburg_2023": ("2023-01-24", "2023-02-28", "Adani short-seller report, late Jan - Feb 2023"),
    # Results counted 4 Jun 2024 (Nifty about -6% that day); exit polls lifted the market on 3 Jun.
    "election_result_day_2024": ("2024-06-04", "2024-06-04", "2024 general election result day, 4 Jun 2024"),
    "election_result_week_2024": ("2024-06-03", "2024-06-07", "2024 general election result week, 3 - 7 Jun 2024"),
    # Nifty peaked ~27 Sep 2024 and bottomed early Mar 2025 amid heavy FPI selling. End approx.
    "fpi_correction_2024_25": ("2024-09-27", "2025-03-31", "Sep 2024 - Mar 2025 correction (FPI selling)"),
}


# ----------------------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | tuple[None, None]:
    """Wilson score interval for a proportion k/n."""
    if n <= 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


# Signals overlap in time: a signal today and one on the same stock tomorrow share almost the whole outcome window
# (the label horizon), so rows are not independent. Every interval below resamples blocks of ``horizon`` consecutive
# trading days (a circular moving-block bootstrap), which keeps both same-day clustering and that overlap.
DEFAULT_BLOCK = Settings.horizon


def day_index(dates=None, n: int | None = None) -> np.ndarray:
    """Trading-day position of each row (weekdays since the first date). With no dates, rows are taken as consecutive
    days in the order given."""
    if dates is None:
        return np.arange(int(n or 0))
    d = np.asarray(pd.to_datetime(np.asarray(dates)).values.astype("datetime64[D]"))
    bad = np.isnat(d)
    if len(d) == 0 or bad.all():
        return np.arange(len(d))
    # weekend dates (should not occur) are rolled forward so busday_count stays defined
    dd = np.busday_offset(d[~bad], 0, roll="forward")
    out = np.empty(len(d), int)
    out[~bad] = np.busday_count(dd.min(), dd)
    out[bad] = out[~bad].max()                          # undated rows: lumped with the last day (no extra precision)
    return out


def _blocks(day: np.ndarray, block: int | None) -> tuple[np.ndarray, int, int]:
    """Days re-based to 0..D-1, D, and the block length actually used (shortened when the span is too short)."""
    day = np.asarray(day, int)
    day = day - day.min()
    D = int(day.max()) + 1
    L = int(block or DEFAULT_BLOCK)
    L = max(1, min(L, D // 2)) if D >= 2 else 1
    return day, D, L


def block_day_weights(day: np.ndarray, block: int | None, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Moving-block bootstrap as weights: returns (w, day0) where ``w[b, d]`` is how often trading day ``d`` was drawn
    in resample ``b`` (circular blocks of ``block`` consecutive days) and ``day0`` is each row's re-based day, so a
    row's weight is ``w[b, day0]``. Seeded, so the result is deterministic."""
    day, D, L = _blocks(day, block)
    k = -(-D // L)                                      # blocks per resample, covering the span once
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, D, size=(n_boot, k))
    # day weights via a difference array on the circle: +1 at the start, -1 just past the end (wrapped)
    diff = np.zeros((n_boot, D + 1))
    rows = np.repeat(np.arange(n_boot), k)
    s, e = starts.ravel(), starts.ravel() + L
    np.add.at(diff, (rows, s), 1)
    np.add.at(diff, (rows, np.minimum(e, D)), -1)
    wrap = e > D
    np.add.at(diff, (rows[wrap], np.zeros(int(wrap.sum()), int)), 1)
    np.add.at(diff, (rows[wrap], e[wrap] - D), -1)
    return np.cumsum(diff[:, :D], axis=1), day


def block_boot_means(x: np.ndarray, day: np.ndarray, block: int | None = None, n_boot: int = 1000,
                     seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of the mean of ``x`` under the moving-block bootstrap over trading days."""
    x = np.asarray(x, float)
    day, D, L = _blocks(day, block)
    S = np.bincount(day, weights=x, minlength=D)
    C = np.bincount(day, minlength=D).astype(float)
    k = -(-D // L)
    # block sums of each circular block start, from cumulative sums of the doubled series
    cs = np.r_[0.0, np.cumsum(np.r_[S, S])]
    cc = np.r_[0.0, np.cumsum(np.r_[C, C])]
    st = np.arange(D)
    bs, bc = cs[st + L] - cs[st], cc[st + L] - cc[st]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, D, size=(n_boot, k))
    num, den = bs[idx].sum(1), bc[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def mean_ci(x: np.ndarray, dates: np.ndarray, n_boot: int = 1000, seed: int = 0, block: int | None = None) -> tuple:
    """Mean with a 95% bootstrap interval that resamples blocks of ``block`` consecutive trading days
    (default: the label horizon).

    Signals on the same day move together (one market shock hits all of them), and signals on nearby days share most
    of their outcome window, so resampling rows (or single days) would overstate the precision.
    """
    x = np.asarray(x, float)
    if len(x) == 0:
        return (None, None, None)
    m = float(x.mean())
    if len(x) < 2:
        return (m, None, None)
    day = day_index(dates, len(x))
    if len(np.unique(day)) < 2:  # one day only: fall back to a t interval on rows
        se = x.std(ddof=1) / math.sqrt(len(x))
        return (m, m - 1.96 * se, m + 1.96 * se)
    bm = block_boot_means(x, day, block, n_boot, seed)
    lo, hi = np.nanquantile(bm, [0.025, 0.975])
    return (m, float(lo), float(hi))


def _r(v, nd=4):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), nd)


# ----------------------------------------------------------------------------- preparation

def prepare(oos: pd.DataFrame, cutoff=RESEARCH_END) -> tuple[pd.DataFrame, dict]:
    """Keep research-period rows only: decided on or before `cutoff` and resolved by it."""
    df = oos.copy()
    df["date"] = pd.to_datetime(df["date"])
    n0 = len(df)
    cutoff = pd.Timestamp(cutoff)
    df = df[df["date"] <= cutoff]
    n_after = n0 - len(df)
    n_unresolved = 0
    if "label_end" in df.columns:
        le = pd.to_datetime(df["label_end"])
        bad = le.notna() & (le > cutoff)
        n_unresolved = int(bad.sum())
        df = df[~bad]
    df = df[df["label"].notna() & df["r_mult"].notna()]
    if "candidate" not in df.columns:
        df["candidate"] = False
    df["candidate"] = df["candidate"].fillna(False).astype(bool)
    info = {"cutoff": str(cutoff.date()), "rows_in": n0, "rows_used": len(df),
            "dropped_after_cutoff": int(n_after), "dropped_outcome_after_cutoff": n_unresolved}
    return df.reset_index(drop=True), info


# ----------------------------------------------------------------------------- data-defined windows

def market_days(df: pd.DataFrame) -> pd.DataFrame:
    """One row per date with point-in-time market columns (as the frame recorded them that day)."""
    out = pd.DataFrame(index=pd.Index(sorted(df["date"].unique()), name="date"))
    g = df.groupby("date")
    if "vix_pct" in df.columns:
        out["vix_pct"] = g["vix_pct"].median()
    if "idx_above_ma200" in df.columns:
        out["idx_above_ma200"] = g["idx_above_ma200"].median()
    if "ret_1" in df.columns:
        # equal-weight market move that day; each stock's move clipped to +-20% so a missed
        # corporate action (e.g. an unadjusted split) cannot fake a crash
        out["ew_ret_1"] = df["ret_1"].clip(-0.2, 0.2).groupby(df["date"]).mean()
    return out


def data_windows(df: pd.DataFrame) -> tuple[dict[str, tuple[set, str]], list[str]]:
    """Windows found from the frame's own point-in-time columns. Returns {name: (dates, desc)}, notes."""
    mk = market_days(df)
    w: dict[str, tuple[set, str]] = {}
    notes: list[str] = []
    if "vix_pct" in mk and mk["vix_pct"].notna().any():
        v = mk["vix_pct"].dropna()
        # point-in-time: each day's own volatility percentile (vs its own past) is in its top 5%
        w["vol_pit_top5"] = (set(v.index[v >= 0.95]),
                             "Days whose own point-in-time volatility percentile was >= 95%")
        # descriptive: the worst 5% of days in this sample by that same percentile. The cut is a
        # sample quantile, which is fine for grouping results, never for making a prediction.
        q = float(v.quantile(0.95))
        w["vol_worst5pct_days"] = (set(v.index[v >= q]),
                                   f"Worst 5% of days in the sample by volatility percentile (>= {q:.3f})")
    else:
        notes.append("vix_pct missing: volatility windows skipped")
    if "idx_above_ma200" in mk and mk["idx_above_ma200"].notna().any():
        a = mk["idx_above_ma200"].dropna()
        w["market_below_ma200"] = (set(a.index[a < 0.5]), "Market index below its 200-day average")
        w["market_above_ma200"] = (set(a.index[a >= 0.5]), "Market index above its 200-day average")
    else:
        notes.append("idx_above_ma200 missing: trend windows skipped")
    if "ew_ret_1" in mk and mk["ew_ret_1"].notna().any():
        r = mk["ew_ret_1"].dropna()
        worst = r.nsmallest(10)
        w["worst10_market_days"] = (set(worst.index),
                                    "10 largest one-day drops of the equal-weight market ("
                                    + ", ".join(f"{d.date()} {x:+.1%}" for d, x in worst.items()) + ")")
    else:
        notes.append("ret_1 missing: worst-day window skipped")
    return w, notes


# ----------------------------------------------------------------------------- scoring

def score_window(sub: pd.DataFrame, min_signals: int = MIN_SIGNALS) -> dict:
    out: dict = {"days": int(sub["date"].nunique()), "stock_days": int(len(sub))}
    base_r = float(sub["r_mult"].mean()) if len(sub) else None
    cand = sub[sub["candidate"]]
    out["baseline_all"] = {"n": int(len(sub)), "hit_rate": _r(sub["label"].mean() if len(sub) else None),
                           "avg_r": _r(base_r)}
    out["baseline_candidates"] = {"n": int(len(cand)), "hit_rate": _r(cand["label"].mean() if len(cand) else None),
                                  "avg_r": _r(cand["r_mult"].mean() if len(cand) else None)}
    for lv in LEVELS:
        s = sub[sub["level"] == lv]
        n = int(len(s))
        k = int(s["label"].sum())
        # hit rate: same block bootstrap as avg R (Wilson would treat overlapping rows as independent)
        _, lo, hi = mean_ci(s["label"].to_numpy(float), s["date"].to_numpy())
        m, rlo, rhi = mean_ci(s["r_mult"].to_numpy(), s["date"].to_numpy())
        d = {"n": n, "hit_rate": _r(k / n if n else None), "hit_ci95": [_r(lo), _r(hi)],
             "avg_r": _r(m), "avg_r_ci95": [_r(rlo), _r(rhi)],
             "mean_prob": _r(s["prob"].mean() if n and "prob" in s else None),
             "calib_gap": _r(s["prob"].mean() - s["label"].mean() if n and "prob" in s else None)}
        out[lv] = d
    h = out["HIGH"]
    if h["n"] < min_signals:
        out["verdict"] = "too few to judge"
        out["high_beats_baseline"] = None
    else:
        beat_all = h["avg_r"] > out["baseline_all"]["avg_r"]
        cr = out["baseline_candidates"]["avg_r"]
        beat_cand = cr is None or h["avg_r"] > cr
        out["high_beats_baseline"] = bool(beat_all)
        out["high_beats_candidates"] = bool(beat_cand)
        # "clearly" = the block-bootstrap interval sits above the all-stock baseline
        clear = h["avg_r_ci95"][0] is not None and h["avg_r_ci95"][0] > out["baseline_all"]["avg_r"]
        if beat_all and clear:
            out["verdict"] = "HIGH clearly beat baseline"
        elif beat_all:
            out["verdict"] = "HIGH beat baseline (not clearly)"
        else:
            out["verdict"] = "HIGH did not beat baseline"
    out["n_signals"] = int(out["HIGH"]["n"] + out["LOW"]["n"])
    return out


def stress_report(oos: pd.DataFrame, cutoff=RESEARCH_END, min_signals: int = MIN_SIGNALS) -> dict:
    """Score the OOS predictions in every stress window. Returns a JSON-serialisable dict."""
    df, info = prepare(oos, cutoff)
    windows = []
    full = score_window(df, min_signals)
    windows.append({"name": "full_period", "kind": "all",
                    "start": str(df["date"].min().date()) if len(df) else None,
                    "end": str(df["date"].max().date()) if len(df) else None,
                    "description": "Whole research period (reference)", **full})
    for name, (a, b, desc) in CALENDAR_WINDOWS.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        sub = df[(df["date"] >= a) & (df["date"] <= b)]
        windows.append({"name": name, "kind": "calendar", "start": str(a.date()), "end": str(b.date()),
                        "description": desc, "in_data": bool(len(sub)), **score_window(sub, min_signals)})
    dw, notes = data_windows(df)
    for name, (dates, desc) in dw.items():
        sub = df[df["date"].isin(dates)]
        ds = sorted(dates)
        windows.append({"name": name, "kind": "data", "start": str(ds[0].date()) if ds else None,
                        "end": str(ds[-1].date()) if ds else None, "description": desc,
                        "in_data": bool(len(sub)), **score_window(sub, min_signals)})
    return {"info": {**info, "min_signals": min_signals,
                     "r_interval": f"95% bootstrap resampling blocks of {DEFAULT_BLOCK} consecutive trading days "
                                   "(1000 draws, seed 0)",
                     "hit_interval": f"95% bootstrap resampling blocks of {DEFAULT_BLOCK} consecutive trading days",
                     "calib_gap": "mean prob minus mean label; positive = over-confident",
                     "notes": notes},
            "windows": windows}


def stress_table_text(report: dict) -> str:
    """Plain-text table, one row per window."""
    def f(v, fmt):
        return "-" if v is None else format(v, fmt)

    hdr = (f"{'window':<26}{'days':>5}{'#HI':>5}{'#LO':>5}  {'HI hit [95%]':<20}{'HI avgR [95%]':<23}"
           f"{'LO avgR':>8}{'cand R':>8}{'all R':>8}{'HI gap':>8}  verdict")
    lines = [hdr, "-" * len(hdr)]
    for w in report["windows"]:
        h, lo = w["HIGH"], w["LOW"]
        hit = f"{f(h['hit_rate'], '.2f')} [{f(h['hit_ci95'][0], '.2f')},{f(h['hit_ci95'][1], '.2f')}]"
        ar = f"{f(h['avg_r'], '+.2f')} [{f(h['avg_r_ci95'][0], '+.2f')},{f(h['avg_r_ci95'][1], '+.2f')}]"
        lines.append(f"{w['name'][:25]:<26}{w['days']:>5}{h['n']:>5}{lo['n']:>5}  {hit:<20}{ar:<23}"
                     f"{f(lo['avg_r'], '+.2f'):>8}{f(w['baseline_candidates']['avg_r'], '+.2f'):>8}"
                     f"{f(w['baseline_all']['avg_r'], '+.2f'):>8}{f(h['calib_gap'], '+.3f'):>8}  {w['verdict']}")
    i = report["info"]
    lines.append("")
    lines.append(f"Rows used {i['rows_used']} of {i['rows_in']} (cutoff {i['cutoff']}; dropped "
                 f"{i['dropped_after_cutoff']} decided after it, {i['dropped_outcome_after_cutoff']} resolving after it). "
                 f"R = average r_mult; gap = HIGH mean prob - hit rate. Fewer than {i['min_signals']} HIGH = too few to judge.")
    for n in i.get("notes", []):
        lines.append(f"Note: {n}")
    return "\n".join(lines)
