"""Fast within-date percentile ranks and per-stock rolling windows for a long (symbol, date) panel.

Both give exactly the numbers pandas gives (``groupby("date")[c].rank(pct=True)``, and ``rolling`` / ``shift`` /
``diff`` run stock by stock); they only avoid redoing the grouping work for every column and every stock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer


class DateRanker:
    """Percentile rank (average for ties, NaN kept, divided by the day's count of values) within each date.

    Rows are laid out once in a dense (date x slot) matrix; each column is then ranked with one row-wise sort.
    Same result as ``df.groupby(date)[col].rank(pct=True)``: tied values get the mean of their 1-based positions,
    which is exact in floating point, divided by the number of non-NaN values that day."""

    def __init__(self, dates):
        d = pd.Series(dates)
        self.ok = bool(d.notna().all())          # NaT dates: groupby drops them; leave those to pandas
        codes, uniq = pd.factorize(d.to_numpy(), sort=False)
        self.codes = codes.astype(np.int64)
        self.n_groups = len(uniq)
        n = len(codes)
        if not n:
            self.slot, self.width = np.zeros(0, np.int64), 0
            return
        order = np.argsort(self.codes, kind="stable")
        sc = self.codes[order]
        starts = np.searchsorted(sc, np.arange(self.n_groups))
        self.slot = np.empty(n, np.int64)
        self.slot[order] = np.arange(n) - starts[sc]
        self.width = int(np.bincount(self.codes, minlength=self.n_groups).max())

    def pct_rank(self, values) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        if not len(v):
            return np.zeros(0)
        flat = self.codes * self.width + self.slot          # cell of each row in the (date x slot) matrix
        M = np.full(self.n_groups * self.width, np.nan)
        M[flat] = v
        M = M.reshape(self.n_groups, self.width)
        order = np.argsort(M, axis=1)                          # NaN last in each row; tie order does not matter
        order += (np.arange(self.n_groups) * self.width)[:, None]
        order = order.ravel()
        sv = M.ravel()[order].reshape(M.shape)
        col = np.arange(self.width)
        newval = np.ones(sv.shape, bool)
        newval[:, 1:] = sv[:, 1:] != sv[:, :-1]                 # start of a run of tied values (NaN never ties)
        endm = np.ones(sv.shape, bool)
        endm[:, :-1] = newval[:, 1:]                            # end of a run
        rstart = np.maximum.accumulate(np.where(newval, col, 0), axis=1)
        rend = np.minimum.accumulate(np.where(endm, col, self.width)[:, ::-1], axis=1)[:, ::-1]
        cnt = (~np.isnan(M)).sum(1, keepdims=True).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            pct = ((rstart + 1) + (rend + 1)) / 2 / cnt         # mean 1-based position of the tie run / count
        pct[np.isnan(sv)] = np.nan
        R = np.empty(M.size)
        R[order] = pct.ravel()
        return R[flat]

    def rank_series(self, s: pd.Series) -> pd.Series:
        """Like ``s.groupby(dates).rank(pct=True)`` for a numeric series aligned to the dates given."""
        if not self.ok or not (pd.api.types.is_float_dtype(s.dtype) or pd.api.types.is_integer_dtype(s.dtype)):
            raise TypeError("DateRanker.rank_series needs a numeric series and dates without NaT")
        return pd.Series(self.pct_rank(s.to_numpy(float)), index=s.index, dtype=float)


class GroupWindow(BaseIndexer):
    """Trailing window of ``window_size`` rows that never reaches back past the start of the row's own stock block
    (``group_start``: per row, index of the first row of its block; blocks contiguous and sorted by date).
    ``rolling(GroupWindow(...), min_periods=w)`` then equals running ``rolling(w, min_periods=w)`` stock by stock."""

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        i = np.arange(num_values, dtype=np.int64)
        start = np.maximum(i - self.window_size + 1, self.group_start[:num_values]).astype(np.int64)
        return start, i + 1


class StockBlocks:
    """Row layout of a frame sorted by (symbol, date): block starts, position within the block, and helpers for
    per-stock shift / diff / rolling that give the same numbers as doing each stock separately."""

    def __init__(self, symbols):
        sym = pd.factorize(pd.Series(symbols), use_na_sentinel=False)[0]     # integer codes: cheap to compare
        n = len(sym)
        new = np.ones(n, bool)
        if n > 1:
            new[1:] = sym[1:] != sym[:-1]
        self.n = n
        self.starts = np.flatnonzero(new)
        self.ends = np.r_[self.starts[1:], n].astype(np.int64)
        sizes = self.ends - self.starts
        self.codes = np.repeat(np.arange(len(self.starts)), sizes)
        self.group_start = np.repeat(self.starts, sizes).astype(np.int64)
        self.pos = np.arange(n) - self.group_start
        self.size = np.repeat(sizes, sizes).astype(np.int64)

    def shift(self, x, k: int) -> np.ndarray:
        """Value k rows back (k > 0) or ahead (k < 0) within the stock; NaN outside it."""
        x = np.asarray(x, dtype=float)
        out = np.full(self.n, np.nan)
        if k > 0:
            out[k:] = x[:-k]
            out[self.pos < k] = np.nan
        elif k < 0:
            out[:k] = x[-k:]
            out[self.pos >= self.size + k] = np.nan
        else:
            out[:] = x
        return out

    def diff(self, x, k: int = 1) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return x - self.shift(x, k)

    def rolling(self, x, w: int, min_periods: int | None = None) -> pd.core.window.rolling.Rolling:
        """``rolling(w, min_periods)`` (default ``min_periods=w``) run stock by stock; index = row position."""
        return pd.Series(np.asarray(x, dtype=float)).rolling(GroupWindow(window_size=w, group_start=self.group_start),
                                                             min_periods=w if min_periods is None else min_periods)
