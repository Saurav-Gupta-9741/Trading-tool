"""Check #1 path sampler.

Default engine: a block bootstrap of the stock's own last year of daily bars (each bar stored relative to the previous
close, so gaps and intraday ranges are kept), rescaled to today's volatility. It needs no GPU and no downloads.
When Kronos is switched on (CE_USE_KRONOS=1 and weights reachable) ``ce.models.kronos`` supplies the paths instead.

Adaptive sampling: start with `n0` paths; if the estimate sits within 2 standard errors of the decision line, add paths
up to `n_max`. Most stocks settle at n0, which is the efficiency win over a fixed 1,000.
"""
from __future__ import annotations

import numpy as np


def relative_bars(o, h, l, c):
    pc = c[:-1]
    return np.stack([o[1:] / pc, h[1:] / pc, l[1:] / pc, c[1:] / pc], axis=1)  # (n-1, 4)


def sample_paths(rel: np.ndarray, n: int, horizon: int, rng: np.random.Generator, block: int = 5,
                 vol_scale: float = 1.0, log_rel: np.ndarray | None = None) -> np.ndarray:
    """Return (n, horizon, 4) relative bars. Blocks keep short-range volatility clustering. ``log_rel``: ``np.log(rel)``
    if already at hand (the log of each drawn bar is then looked up instead of recomputed; same numbers)."""
    m = len(rel)
    nb = int(np.ceil(horizon / block))
    starts = rng.integers(0, max(m - block, 1), size=(n, nb))
    idx = np.clip((starts[..., None] + np.arange(block)).reshape(n, -1)[:, :horizon], 0, m - 1)
    if vol_scale != 1.0:
        lb = log_rel[idx] if log_rel is not None else np.log(rel[idx])
        mu = lb[..., 3:4].mean()
        lb -= mu                     # exp((lb - mu) * vol_scale + mu), computed in place in the same order
        lb *= vol_scale
        lb += mu
        return np.exp(lb, out=lb)
    return rel[idx]


def path_check(o, h, l, c, atr_t: float, horizon: int, target_atr: float, stop_atr: float, decision: float,
               rng: np.random.Generator, n0: int = 200, n_max: int = 1000, lookback: int = 250) -> tuple[float, int]:
    """Probability that +target is hit before -stop, from bootstrapped futures. Returns (prob, paths_used)."""
    o, h, l, c = (np.asarray(x[-(lookback + 1):], float) for x in (o, h, l, c))
    if len(c) < 60 or not np.isfinite(atr_t):
        return np.nan, 0
    rel = relative_bars(o, h, l, c)
    return path_prob(rel, np.log(rel), np.log(rel[:, 3]), c[-1], atr_t, horizon, target_atr, stop_atr, decision,
                     rng, n0, n_max)


def path_prob(rel, log_rel, log_ret, last_close, atr_t, horizon, target_atr, stop_atr, decision, rng, n0=200,
              n_max=1000) -> tuple[float, int]:
    """``path_check`` from the stock's relative bars (``relative_bars`` of its last lookback+1 bars, at least 60),
    their logs and the log close-to-close returns (``np.log(rel[:, 3])``), and the decision day's close."""
    lr = log_ret
    recent, longer = lr[-20:].std(), lr.std()
    scale = float(np.clip(recent / longer, 0.5, 2.0)) if longer > 0 else 1.0
    hits, n = [], 0
    step = n0
    while n < n_max:
        bars = sample_paths(rel, step, horizon, rng, vol_scale=scale, log_rel=log_rel)
        entry = bars[:, 0, 0]  # open of t+1 relative to close_t
        up = 1 + target_atr * (atr_t / last_close) / entry
        dn = 1 - stop_atr * (atr_t / last_close) / entry
        # express barriers relative to entry
        res = _barrier_from_entry(bars, up, dn)
        hits.append(res)
        n += step
        p = np.concatenate(hits).mean()
        se = np.sqrt(max(p * (1 - p), 1e-4) / n)
        if abs(p - decision) > 2 * se:
            break
        step = min(n0 * 2, n_max - n)
    return float(np.concatenate(hits).mean()), n


def path_outcomes(o, h, l, c, atr_t: float, horizon: int, target_atr: float, stop_atr: float,
                  rng: np.random.Generator, n: int = 1000, lookback: int = 250) -> tuple[float, float, float]:
    """Share of bootstrapped futures (the same sampler and barrier rules as ``path_check``) where the target is hit
    first, the stop is hit first, or neither within ``horizon`` days. Uses only the bars passed in (up to the decision
    day). Returns (target_first, stop_first, neither), summing to 1, or three NaNs when there is too little history."""
    o, h, l, c = (np.asarray(x[-(lookback + 1):], float) for x in (o, h, l, c))
    if len(c) < 60 or not np.isfinite(atr_t) or atr_t <= 0:
        return np.nan, np.nan, np.nan
    rel = relative_bars(o, h, l, c)
    lr = np.log(rel[:, 3])
    recent, longer = lr[-20:].std(), lr.std()
    scale = float(np.clip(recent / longer, 0.5, 2.0)) if longer > 0 else 1.0
    bars = sample_paths(rel, n, horizon, rng, vol_scale=scale, log_rel=np.log(rel))
    entry = bars[:, 0, 0]
    up = 1 + target_atr * (atr_t / c[-1]) / entry
    dn = 1 - stop_atr * (atr_t / c[-1]) / entry
    t_up, t_dn, big = _first_hits(bars, up, dn)
    win = (t_up < t_dn) & (t_up < big)
    loss = (t_dn <= t_up) & (t_dn < big)
    return float(win.mean()), float(loss.mean()), float(1 - win.mean() - loss.mean())


def _first_hits(bars, up_mult, dn_mult):
    """Per path, the first day the upper and the lower barrier are touched (``big`` = never); a day touching both
    counts as the stop, as in the real labels."""
    n, H, _ = bars.shape
    closes = np.cumprod(bars[:, :, 3], axis=1)
    prev = np.empty((n, H))
    prev[:, 0] = 1.0
    prev[:, 1:] = closes[:, :-1]
    o, h, l = bars[:, :, 0] * prev, bars[:, :, 1] * prev, bars[:, :, 2] * prev
    entry = o[:, 0]
    up, dn = (entry * up_mult)[:, None], (entry * dn_mult)[:, None]
    hit_dn = l <= dn
    hit_up = h >= up
    hit_dn[:, 1:] |= o[:, 1:] <= dn
    hit_up[:, 1:] |= o[:, 1:] >= up
    rows = np.arange(n)
    big = H + 1
    a_dn, a_up = hit_dn.argmax(1), hit_up.argmax(1)
    return np.where(hit_up[rows, a_up], a_up, big), np.where(hit_dn[rows, a_dn], a_dn, big), big


def _barrier_from_entry(bars, up_mult, dn_mult):
    n, H, _ = bars.shape
    closes = np.cumprod(bars[:, :, 3], axis=1)
    prev = np.empty((n, H))
    prev[:, 0] = 1.0
    prev[:, 1:] = closes[:, :-1]
    o, h, l = bars[:, :, 0] * prev, bars[:, :, 1] * prev, bars[:, :, 2] * prev
    entry = o[:, 0]
    up, dn = (entry * up_mult)[:, None], (entry * dn_mult)[:, None]
    hit_dn = l <= dn
    hit_up = h >= up
    hit_dn[:, 1:] |= o[:, 1:] <= dn
    hit_up[:, 1:] |= o[:, 1:] >= up
    rows = np.arange(n)
    big = H + 1
    a_dn, a_up = hit_dn.argmax(1), hit_up.argmax(1)        # first day hit (0 if never: checked next)
    t_dn = np.where(hit_dn[rows, a_dn], a_dn, big)
    t_up = np.where(hit_up[rows, a_up], a_up, big)
    return ((t_up < t_dn) & (t_up < big)).astype(float)
