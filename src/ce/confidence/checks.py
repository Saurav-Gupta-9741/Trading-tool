"""The voting checks. Each returns a score and a vote: +1 supports a long setup, 0 neutral, -1 against.

Active in this build: 1 paths, 2 look-alikes, 5 smart money, 6 cross-market.
Checks 3+4 (LLM judge with self-consistency) vote only when CE_USE_LLM=1; otherwise they abstain and the
agreement thresholds scale to the checks that are on.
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


def smart_money(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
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


def cross_market(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Nifty trend, sector (or index) relative strength, VIX regime, plus USD/INR and crude moves when present."""
    trend = np.where(df["idx_above_ma200"].to_numpy(float) == 1, 1, -1).astype(float)
    trend[~np.isfinite(df["idx_above_ma200"].to_numpy(float))] = 0
    mom = np.sign(np.nan_to_num(df["idx_ret_20"].to_numpy(float)))
    rs = df["rs_sector_60"].to_numpy(float)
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
