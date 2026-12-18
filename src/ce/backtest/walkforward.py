"""Walk-forward splits with purge, embargo and a locked holdout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class HoldoutViolation(RuntimeError):
    pass


def holdout_start(dates: pd.Series | pd.DatetimeIndex, months: int) -> pd.Timestamp:
    last = pd.Timestamp(pd.Series(dates).max())
    return last - pd.DateOffset(months=months)


def research_mask(df: pd.DataFrame, h_start: pd.Timestamp) -> pd.Series:
    """Rows usable for research: decision date AND the whole label window end before the holdout starts."""
    return (df["date"] < h_start) & (df["label_end"] < h_start)


def assert_no_holdout(df: pd.DataFrame, h_start: pd.Timestamp, where: str = "") -> None:
    bad = (df["date"] >= h_start) | (df["label_end"] >= h_start)
    if bool(bad.any()):
        raise HoldoutViolation(f"{int(bad.sum())} rows touch the locked holdout ({h_start.date()}) {where}")


def effective_embargo(embargo_days: int, horizon: int) -> int:
    """Embargo actually used: at least one full label horizon, so a longer horizon widens it automatically (the
    purge already follows each row's own label_end)."""
    return max(int(embargo_days), int(horizon))


@dataclass
class Fold:
    k: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward(df: pd.DataFrame, train_years_min: int, test_months: int, embargo_days: int,
                 trading_days: pd.DatetimeIndex) -> list[Fold]:
    """Expanding-window folds. Train rows must (a) have their label window end before test_start (purge) and
    (b) have a decision date at least `embargo_days` trading days before test_start (embargo)."""
    td = pd.DatetimeIndex(sorted(trading_days))
    start = df["date"].min()
    first_test = start + pd.DateOffset(years=train_years_min)
    last = df["date"].max()
    folds, k = [], 0
    ts = first_test
    while ts <= last:
        te = min(ts + pd.DateOffset(months=test_months) - pd.Timedelta(days=1), last)
        pos = td.searchsorted(ts)
        emb_cut = td[max(pos - embargo_days, 0)]
        train = df.index[(df["label_end"] < ts) & (df["date"] < emb_cut)].to_numpy()
        test = df.index[(df["date"] >= ts) & (df["date"] <= te)].to_numpy()
        if len(test) and len(train):
            folds.append(Fold(k, train, test, pd.Timestamp(ts), pd.Timestamp(te)))
            k += 1
        ts = ts + pd.DateOffset(months=test_months)
    return folds


def inner_split(df: pd.DataFrame, train_idx: np.ndarray, months: int, embargo_days: int,
                trading_days: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Split a fold's train rows into fit-part and a later calibration-part, purged and embargoed the same way."""
    sub = df.loc[train_idx]
    cal_start = sub["date"].max() - pd.DateOffset(months=months)
    td = pd.DatetimeIndex(sorted(trading_days))
    emb_cut = td[max(td.searchsorted(cal_start) - embargo_days, 0)]
    fit = sub.index[(sub["label_end"] < cal_start) & (sub["date"] < emb_cut)].to_numpy()
    cal = sub.index[sub["date"] >= cal_start].to_numpy()
    return fit, cal
