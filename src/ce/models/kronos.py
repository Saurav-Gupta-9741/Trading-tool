"""Kronos adapter (github.com/shiyu-coder/Kronos). OFF by default.

Kronos is a decoder-only foundation model for K-line (OHLCV) data. Its code is MIT-licensed on GitHub; weights are on
Hugging Face (NeoQuasar/Kronos-small, Kronos-base). It is not on PyPI: clone the repo and put it on PYTHONPATH, or set
CE_KRONOS_REPO to its folder. On the build machine Hugging Face was unreachable, so this adapter is written to the
repo's documented API but has NOT been run. Switch on with CE_USE_KRONOS=1 after `ce kronos-smoke` passes.

CPU sizing: Kronos-small (~25M params) with 60-200 samples per stock for 10-15 cascade candidates a night is fine on a
laptop CPU; 1,000 paths x 100 stocks needs the cloud GPU (rule 9).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_PRED = None


def available() -> bool:
    return os.getenv("CE_USE_KRONOS", "0") == "1"


def _predictor(device: str = "cpu", size: str = "small"):
    global _PRED
    if _PRED is None:
        repo = os.getenv("CE_KRONOS_REPO")
        if repo and repo not in sys.path:
            sys.path.insert(0, repo)
        from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore

        tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
        mdl = Kronos.from_pretrained(f"NeoQuasar/Kronos-{size}")
        _PRED = KronosPredictor(mdl, tok, device=device, max_context=512)
    return _PRED


def sample_relative_bars(hist: pd.DataFrame, horizon: int, n_paths: int, device: str = "cpu",
                         future_dates: pd.DatetimeIndex | None = None, temperature: float = 1.0,
                         top_p: float = 0.9) -> np.ndarray:
    """Return (n_paths, horizon, 4) bars relative to each previous close, the same shape as the bootstrap sampler,
    so check #1 can use either engine."""
    pred = _predictor(device)
    x = hist[["open", "high", "low", "close", "volume"]].tail(400).copy()
    x["amount"] = x["close"] * x["volume"]
    xt = pd.Series(pd.to_datetime(hist["date"].tail(400).values))
    if future_dates is None:
        future_dates = pd.bdate_range(xt.iloc[-1] + pd.Timedelta(days=1), periods=horizon)
    yt = pd.Series(future_dates)
    out = np.empty((n_paths, horizon, 4))
    last = float(x["close"].iloc[-1])
    for i in range(n_paths):
        df = pred.predict(df=x.reset_index(drop=True), x_timestamp=xt, y_timestamp=yt, pred_len=horizon,
                          T=temperature, top_p=top_p, sample_count=1, verbose=False)
        c = df["close"].to_numpy()
        prev = np.r_[last, c[:-1]]
        out[i] = np.stack([df["open"] / prev, df["high"] / prev, df["low"] / prev, c / prev], axis=1)
    return out
