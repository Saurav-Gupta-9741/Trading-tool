"""Chronos-2 adapter (amazon-science/chronos-forecasting, Apache-2.0). OFF by default; a benchmark, not a vote.

Chronos-2 gives quantile forecasts of the close, not OHLC paths, so it cannot judge "target before stop". It is used to
estimate P(close at horizon >= target), which is compared against check #1 in the report. Weights come from Hugging
Face (amazon/chronos-2), which was unreachable on the build machine: written to the package's documented API, not run.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

_PIPE = None


def available() -> bool:
    return os.getenv("CE_USE_CHRONOS", "0") == "1"


def prob_above(close_hist: pd.Series, horizon: int, level: float, device: str = "cpu") -> float:
    global _PIPE
    if _PIPE is None:
        from chronos import Chronos2Pipeline  # type: ignore

        _PIPE = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
    qs = np.linspace(0.05, 0.95, 19)
    df = pd.DataFrame({"id": "x", "timestamp": pd.RangeIndex(len(close_hist)), "target": close_hist.to_numpy()})
    pred = _PIPE.predict_df(df, prediction_length=horizon, quantile_levels=list(qs))
    last = pred.iloc[-1]
    vals = np.array([last[str(q)] if str(q) in last else last[q] for q in qs], float)
    return float(1 - np.interp(level, vals, qs, left=0.0, right=1.0))
