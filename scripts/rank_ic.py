"""Daily rank IC of a ranking score against the realised forward return: rank_ic.py OOS.parquet [score] [every].
Mean Spearman correlation per decision date, with a t-stat on non-overlapping dates (every `every` trading days,
default 20, so overlapping forward windows are not counted twice). Also the IC against the vol-normalised return."""
import sys

import numpy as np
import pandas as pd

o = pd.read_parquet(sys.argv[1])
score = sys.argv[2] if len(sys.argv) > 2 else ("rank_score" if "rank_score" in o else "fwd_mid")
every = int(sys.argv[3]) if len(sys.argv) > 3 else 20
o = o.dropna(subset=[score, "fwd_ret"])
o["z"] = o["fwd_ret"] / o["atr_pct"]


def ic(col):
    d = o.groupby("date").apply(lambda g: g[score].rank().corr(g[col].rank()) if len(g) > 10 else np.nan).dropna()
    s = d.iloc[::every]
    return float(d.mean()), float(s.mean() / s.std(ddof=1) * np.sqrt(len(s))), len(s)


for col in ("fwd_ret", "z"):
    m, t, n = ic(col)
    print(f"{sys.argv[1].split('/')[-1]} score={score} vs {col}: IC {m:.4f}  t {t:.2f} (n={n} non-overlapping dates)")
