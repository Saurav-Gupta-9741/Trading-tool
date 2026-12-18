"""Check #2: look-alikes. Find the 50 most similar PAST setups and see how often they won.

The library only ever holds setups whose label window ended before the query date (``label_end < as_of``), so a
look-alike can never be a trade whose outcome was still unknown at decision time. The leakage suite tests this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHAPE_LAGS = (5, 10, 15, 20, 30, 40, 50, 60)
EMB_FEATURES = ["ret_5", "ret_20", "ret_60", "vol_20", "vol_ratio", "rsi_14", "dist_ma50", "dist_ma200",
                "dist_hi252", "volume_z", "rs_index_20", "idx_ret_20"]


def add_shape(feats: pd.DataFrame) -> pd.DataFrame:
    """Shape of the last 60 candles: log(close_{t-k}/close_t) scaled by 20-day vol. Past-only shifts."""
    order = feats[["symbol", "date"]].reset_index(drop=True).sort_values(["symbol", "date"]).index.to_numpy()
    # already in (symbol, date) order (as build_features returns it): add the columns to a shallow copy (pandas
    # copy-on-write keeps the caller's frame unchanged) instead of copying the whole frame
    f = feats.copy(deep=False) if np.array_equal(order, np.arange(len(feats))) else feats.take(order)
    lc = np.log(f["close"])
    g = lc.groupby(f["symbol"])
    scale = (f["vol_20"] * np.sqrt(20)).replace(0, np.nan)
    new = {f"shape_{k}": (g.shift(k) - lc) / scale for k in SHAPE_LAGS}
    for c, v in new.items():
        f[c] = v
    return f


def emb_cols() -> list[str]:
    return EMB_FEATURES + [f"shape_{k}" for k in SHAPE_LAGS]


class LookalikeIndex:
    def __init__(self, k: int = 50):
        self.k = k
        self.index = None

    def fit(self, lib: pd.DataFrame, as_of: pd.Timestamp) -> "LookalikeIndex":
        import faiss

        lib = lib[(lib["label_end"] < as_of) & lib["label"].notna()].dropna(subset=emb_cols())
        X = lib[emb_cols()].to_numpy(np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xs = np.ascontiguousarray((X - self.mu) / self.sd, dtype=np.float32)
        self.index = faiss.IndexFlatL2(Xs.shape[1])
        self.index.add(Xs)
        self.y = lib["label"].to_numpy(float)
        self.r = lib["r_mult"].to_numpy(float)
        self.base = float(self.y.mean()) if len(self.y) else np.nan
        self.as_of = as_of
        self.n = len(self.y)
        return self

    def query(self, q: pd.DataFrame) -> pd.DataFrame:
        X = q[emb_cols()].to_numpy(np.float32)
        ok = np.isfinite(X).all(1)
        out = pd.DataFrame({"la_win": np.nan, "la_r": np.nan}, index=q.index)
        if self.index is None or self.n < self.k or not ok.any():
            return out
        Xs = np.ascontiguousarray((X[ok] - self.mu) / self.sd, dtype=np.float32)
        _, I = self.index.search(Xs, self.k)
        out.loc[q.index[ok], "la_win"] = self.y[I].mean(1)
        out.loc[q.index[ok], "la_r"] = self.r[I].mean(1)
        return out
