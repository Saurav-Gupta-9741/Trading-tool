"""The voting checks. Each returns a score and a vote: +1 supports a long setup, 0 neutral, -1 against.

Active in this build: 1 paths, 2 look-alikes, 5 smart money, 6 cross-market.
Checks 3+4 (LLM judge with self-consistency) vote only when CE_USE_LLM=1; otherwise they abstain and the
agreement thresholds scale to the checks that are on.

Smart money and cross-market are "learned specialists" by default (``Settings.learned_checks``): each is a small,
regularised logistic model on its own feature group, fitted on a fold's training rows only, so its signs and weights
come from the data. Real NSE 2015-2025 diagnostics showed the old hand-set rules (kept as ``smart_money_rule`` and
``cross_market_rule`` for comparison) pointed the wrong way: cross-market's -1 vote and high volatility did better
than its +1. Vote cut-offs are learned per fold too (``learn_margin``).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

CHECKS = ["paths", "lookalike", "llm_judge", "smart_money", "cross_market"]


def vote_from_prob(p: np.ndarray, base: float, margin: float = 0.03) -> np.ndarray:
    v = np.zeros(len(p))
    v[p >= base + margin] = 1
    v[p <= base - margin] = -1
    v[~np.isfinite(p)] = 0
    return v


def smart_money_rule(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Delivery-% spike and volume spike in the direction of price. Bulk/block deals and insider (PIT) buys add to
    the score when those columns exist (``bulk_net_buy``, ``insider_net_buy`` as signed z-scores)."""
    d = df["deliv_z"].to_numpy(float) if "deliv_z" in df else np.full(len(df), np.nan)
    s = np.nan_to_num(np.clip(d, -3, 3)) * np.sign(df["ret_5"].to_numpy(float)) * 0.5
    s += np.clip(df["volume_z"].to_numpy(float), -3, 3) * np.sign(df["ret_1"].to_numpy(float)) * 0.3
    for c in ("bulk_net_buy", "insider_net_buy", "oi_buildup"):
        if c in df:
            s += np.nan_to_num(np.clip(df[c].to_numpy(float), -3, 3)) * 0.5
    s = np.nan_to_num(s)
    v = np.where(s > 0.6, 1, np.where(s < -0.6, -1, 0)).astype(float)
    return s, v


def cross_market_rule(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Nifty trend, sector (or index) relative strength, VIX regime, plus USD/INR and crude moves when present."""
    trend = np.where(df["idx_above_ma200"].to_numpy(float) == 1, 1, -1).astype(float)
    trend[~np.isfinite(df["idx_above_ma200"].to_numpy(float))] = 0
    mom = np.sign(np.nan_to_num(df["idx_ret_20"].to_numpy(float)))
    rs = _col(df, "rs_sector_60")
    rs = np.where(np.isfinite(rs), rs, df["rs_index_60"].to_numpy(float))
    rs = np.sign(np.nan_to_num(rs))
    vix = df["vix_pct"].to_numpy(float)
    vix_pen = np.where(np.nan_to_num(vix) > 0.8, -1, 0)
    s = trend + mom + rs + vix_pen
    for c, sign in (("usdinr_ret_20", -1), ("crude_ret_20", -1)):
        if c in df:
            s += sign * np.sign(np.nan_to_num(df[c].to_numpy(float))) * 0.5
    v = np.where(s >= 2, 1, np.where(s <= -2, -1, 0)).astype(float)
    return s, v


# the old names stay importable; they are the hand-set rules
smart_money = smart_money_rule
cross_market = cross_market_rule


def learn_margin(scores: np.ndarray, sd_mult: float) -> float:
    """Data-driven vote margin: ``sd_mult`` x the standard deviation of a check's scores on rows known before the
    test block (the fold's calibration candidates).

    Why a spread-based margin and not a fixed 0.03 or a fixed vote share: a check's scores live on their own scale
    (simulated-path odds spread widely, a regularised specialist's odds barely move), so one fixed margin makes some
    checks vote on almost every row and others never. Scaling by the check's own spread puts every check on the same
    footing: it votes only when it is clearly away from the base rate *for that check*. It uses no labels, so it
    cannot leak outcomes, and unlike a fixed vote share it still lets a check abstain more when its scores bunch
    up. A check with no spread (or too few scores) never votes (margin = inf)."""
    x = np.asarray(scores, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("inf")
    sd = float(np.std(x))
    # spread at floating-point noise level relative to the scores' size means the check is constant
    return sd_mult * sd if sd > 1e-9 * max(1.0, float(np.max(np.abs(x)))) else float("inf")


def vote_with_margin(p: np.ndarray, base: float, margin: float | None) -> np.ndarray:
    """+1 / -1 when the score is above / below ``base`` by at least ``margin`` (None = the old fixed 0.03)."""
    if margin is None:
        return vote_from_prob(np.asarray(p, float), base)
    if not np.isfinite(margin):
        return np.zeros(len(p))
    return vote_from_prob(np.asarray(p, float), base, margin)


# --- learned specialists -------------------------------------------------------------------------------------------

def _col(df: pd.DataFrame, c: str) -> np.ndarray:
    return df[c].to_numpy(float) if c in df else np.full(len(df), np.nan)


def hidden_cols(s) -> tuple:
    """Columns the checks may not read. rs_sector_60 comes from a map of TODAY's index members (India: the Nifty 100),
    so whether a stock has a value tells which stocks later made the index: kept out unless ``static_sector_feature``
    (as for the primary model, features.relative.feature_cols); the checks then fall back to rs_index_60."""
    return () if getattr(s, "static_sector_feature", False) else ("rs_sector_60",)


def _hide(df: pd.DataFrame, cols) -> pd.DataFrame:
    cols = [c for c in cols if c in df]
    return df.drop(columns=cols) if cols else df


def smart_money_features(df: pd.DataFrame) -> pd.DataFrame:
    """Delivery and volume spikes, raw and signed by the recent price move, plus deal / insider / OI flows if present."""
    d, v, r1, r5 = (_col(df, c) for c in ("deliv_z", "volume_z", "ret_1", "ret_5"))
    X = pd.DataFrame({"deliv_z": d, "volume_z": v, "ret_1": r1, "ret_5": r5,
                      "deliv_x_dir5": d * np.sign(r5), "volume_x_dir1": v * np.sign(r1)}, index=df.index)
    for c in ("bulk_net_buy", "insider_net_buy", "oi_buildup"):
        if c in df:
            X[c] = _col(df, c)
    return X


def cross_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Index trend and momentum, the stock's 60-day strength vs its sector (index if no sector), VIX regime, and
    USD/INR and crude moves if present."""
    rs = _col(df, "rs_sector_60")
    rs = np.where(np.isfinite(rs), rs, _col(df, "rs_index_60"))
    X = pd.DataFrame({"idx_above_ma200": _col(df, "idx_above_ma200"), "idx_ret_20": _col(df, "idx_ret_20"),
                      "rs_60": rs, "vix_pct": _col(df, "vix_pct")}, index=df.index)
    for c in ("usdinr_ret_20", "crude_ret_20"):
        if c in df:
            X[c] = _col(df, c)
    return X


SPECIALIST_FEATURES = {"smart_money": smart_money_features, "cross_market": cross_market_features}
SPECIALISTS = tuple(SPECIALIST_FEATURES)


class Specialist:
    """A small regularised logistic model on one check's feature group, predicting the trade label.

    Features are winsorised at the training rows' ``winsor_q`` / ``1 - winsor_q`` quantiles, standardised with the
    training mean and SD, and missing values set to 0 (the training mean). The L2 strength is picked from ``Cs`` on a
    time-ordered split of the training rows (the later ``val_share`` of dates, after an embargo gap of
    ``embargo_days`` dates), then the model is refit on all training rows. Everything is learned from the rows passed
    to ``fit``; nothing later is seen."""

    def __init__(self, name: str, Cs: tuple = (0.001, 0.01, 0.1, 1.0), winsor_q: float = 0.01,
                 val_share: float = 0.25, embargo_days: int = 20, seed: int = 7, hide: tuple = ()):
        self.name, self.Cs, self.winsor_q = name, tuple(Cs), winsor_q
        self.hide = tuple(hide)
        self.val_share, self.embargo_days, self.seed = val_share, embargo_days, seed
        self.cols: list = []
        self.lo = self.hi = self.mu = self.sd = None
        self.lr = None
        self.C = None
        self.base = np.nan
        self.trained_until = None

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.cols].to_numpy(float)
        A = np.clip(A, self.lo, self.hi)
        A = (A - self.mu) / self.sd
        return np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, df: pd.DataFrame) -> "Specialist":
        from sklearn.linear_model import LogisticRegression

        ok = df["label"].notna().to_numpy()
        df = df[ok]
        y = df["label"].to_numpy(int)
        self.base = float(y.mean()) if len(y) else np.nan
        self.trained_until = pd.Timestamp(df["date"].max()) if len(df) else None
        if len(y) == 0 or len(np.unique(y)) < 2:
            return self
        X = SPECIALIST_FEATURES[self.name](_hide(df, getattr(self, "hide", ())))
        A = X.to_numpy(float)
        lo = np.nanquantile(np.where(np.isfinite(A), A, np.nan), self.winsor_q, axis=0) if len(A) else None
        hi = np.nanquantile(np.where(np.isfinite(A), A, np.nan), 1 - self.winsor_q, axis=0) if len(A) else None
        Ac = np.clip(A, lo, hi)
        mu, sd = np.nanmean(Ac, axis=0), np.nanstd(Ac, axis=0)
        keep = np.isfinite(mu) & np.isfinite(sd) & (sd > 0)
        if not keep.any():
            return self
        self.cols = [c for c, k in zip(X.columns, keep) if k]
        self.lo, self.hi, self.mu, self.sd = lo[keep], hi[keep], mu[keep], sd[keep]
        Z = self._z(X)
        dates = pd.DatetimeIndex(df["date"])
        ud = np.sort(dates.unique())
        C = self.Cs[-1]
        n_val = int(len(ud) * self.val_share)
        if len(self.Cs) > 1 and n_val > 0 and len(ud) - n_val - self.embargo_days > 0:
            cut_val = ud[len(ud) - n_val]
            cut_tr = ud[len(ud) - n_val - self.embargo_days]
            tr, va = dates < cut_tr, dates >= cut_val
            if len(np.unique(y[tr])) == 2 and va.sum():
                best = np.inf
                for c in self.Cs:
                    m = LogisticRegression(C=c, max_iter=500).fit(Z[tr], y[tr])
                    p = np.clip(m.predict_proba(Z[va])[:, 1], 1e-6, 1 - 1e-6)
                    ll = -np.mean(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p))
                    if ll < best - 1e-12:
                        best, C = ll, c
        self.C = C
        self.lr = LogisticRegression(C=C, max_iter=500).fit(Z, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.lr is None:
            return np.full(len(df), self.base)
        return self.lr.predict_proba(self._z(SPECIALIST_FEATURES[self.name](_hide(df, getattr(self, "hide", ())))))[:, 1]

    def coefs(self) -> dict:
        if self.lr is None:
            return {}
        return {"C": self.C, **dict(zip(self.cols, np.round(self.lr.coef_[0], 4).tolist()))}


def fit_specialists(train: pd.DataFrame, s) -> dict:
    """Fit every specialist on ``train`` (rows known before the block it will score)."""
    from ce.backtest.walkforward import effective_embargo

    emb = effective_embargo(s.embargo_days, getattr(s, "horizon", s.embargo_days))
    return {n: Specialist(n, s.specialist_Cs, s.specialist_winsor_q, s.specialist_val_share, emb,
                          s.seed, hidden_cols(s)).fit(train) for n in SPECIALISTS}


def required_votes(frac: float, n_active: int) -> int:
    if frac <= 0:
        return 0
    return max(1, math.ceil(frac * n_active - 1e-9))


def signal_levels(prob: np.ndarray, agree: np.ndarray, n_active: int, thr_high: float, thr_low: float,
                  high_frac: float, low_frac: float, candidate: np.ndarray) -> np.ndarray:
    need_hi, need_lo = required_votes(high_frac, n_active), required_votes(low_frac, n_active)
    lvl = np.full(len(prob), "NO TRADE", dtype=object)
    p = np.nan_to_num(prob, nan=-1)
    lo = candidate & (p >= thr_low) & (agree >= need_lo)
    hi = candidate & (p >= thr_high) & (agree >= need_hi)
    lvl[lo] = "LOW"
    lvl[hi] = "HIGH"
    return lvl


MARGIN_CHECKS = ("paths", "lookalike") + SPECIALISTS


def apply_votes(part: pd.DataFrame, bases: dict, s, specialists: dict | None = None,
                margins: dict | None = None) -> tuple[pd.DataFrame, dict | None]:
    """Score smart money / cross-market and set the vote columns of the four non-LLM checks.

    Expects ``p_paths`` and ``la_win`` already on the candidate rows (NaN elsewhere) and ``bases`` = the centre each
    check votes around (``paths`` and ``lookalike``). With ``s.learned_checks`` off this is the old behaviour (hand
    rules, fixed 0.03 margin). With it on, smart money / cross-market come from ``specialists`` (each centred on its
    own training base rate) and every margin is learned: if ``margins`` is None they are learned here from this
    block's candidate scores (no labels used) and returned, so the caller can reuse them on the later block."""
    part = part.copy()
    cand = part["candidate"].to_numpy(bool)
    if not getattr(s, "learned_checks", False) or specialists is None:
        part["s_smart_money"], part["v_smart_money"] = smart_money_rule(part)
        part["s_cross_market"], part["v_cross_market"] = cross_market_rule(_hide(part, hidden_cols(s)))
        for c, col in (("paths", "p_paths"), ("lookalike", "la_win")):
            if col in part and cand.any():
                part.loc[cand, f"v_{c}"] = vote_from_prob(part.loc[cand, col].to_numpy(float), bases[c])
        return part, None
    centre = dict(bases)
    score = {"paths": part["p_paths"].to_numpy(float) if "p_paths" in part else np.full(len(part), np.nan),
             "lookalike": part["la_win"].to_numpy(float) if "la_win" in part else np.full(len(part), np.nan)}
    for n in SPECIALISTS:
        sp = specialists[n]
        p = sp.predict(part)
        part[f"p_{n}"] = p
        part[f"s_{n}"] = np.nan_to_num(p - sp.base)
        score[n], centre[n] = p, sp.base
    if margins is None:
        margins = {c: learn_margin(score[c][cand], s.vote_margin_sd) for c in MARGIN_CHECKS}
    for c in ("paths", "lookalike"):
        if cand.any():
            part.loc[cand, f"v_{c}"] = vote_with_margin(score[c][cand], centre[c], margins[c])
    for n in SPECIALISTS:
        part[f"v_{n}"] = vote_with_margin(score[n], centre[n], margins[n])
    return part, margins
