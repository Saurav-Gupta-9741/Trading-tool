"""Model ids, the registry of ideas that may run as a challenger, and the stricter pass bar from the idea count.

A *model id* names a recipe, not one set of trained weights: the original nightly model keeps its id through its
monthly retrains (the weights' file is in the market's ``model_change`` lines). A new idea gets its own id and may run
as a challenger only after it passed its pre-declared backtest rule on unseen data AND clears the deflated-Sharpe bar
at the running count of every idea ever tried (``ideas_tried`` in autopilot_state.json).

The bar (Bailey and Lopez de Prado 2014, the same maths as ce.backtest.overfit):

    T    = number of non-overlapping 20-day blocks of the idea's unseen-data returns (vs its basket, after costs)
    SR   = mean / standard deviation of those block returns (per block)
    V    = variance of the Sharpe ratios of the versions tried, if known; otherwise 1 / (T - 1), the spread a Sharpe
           ratio estimate has by chance alone over T blocks
    N    = ideas_tried, the count of every pre-declared variant ever tried, this idea included
    SR0  = sqrt(V) * ((1 - g) * z(1 - 1/N) + g * z(1 - 1/(N e)))      g = 0.5772 (Euler), z = normal quantile
    DSR  = probability that the true Sharpe ratio is above SR0, given T, skew and fat tails
           = Phi((SR - SR0) * sqrt(T - 1) / sqrt(1 - skew * SR + (kurtosis - 1) / 4 * SR^2))
    pass = DSR >= 0.95

SR0 is what the best of N ideas with no skill would show by luck, so every idea tried raises it: the bar gets stricter
as the count grows, and a count that is never lowered keeps it honest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ce.backtest.overfit import expected_max_sharpe, probabilistic_sharpe

# The recipe ids of the models running live today (the original ones). The tool account is theirs.
BASELINE_MODELS = {"real": "nightly_rank_v1", "nse_mirror": "nightly_rank_v1", "world_us": "nightly_rank_v1",
                   "world_crypto": "crypto_monthly_rank_v1"}
DSR_BAR = 0.95


def baseline_model(market: str) -> str:
    return BASELINE_MODELS.get(market, "nightly_rank_v1")


def account_name(model_id: str, market: str) -> str:
    """The pretend account a model trades in: ``tool`` for the market's original model, ``model:<id>`` otherwise."""
    return "tool" if model_id == baseline_model(market) else f"model:{model_id}"


def pass_bar(block_returns, n_trials: int, sr_var: float | None = None) -> dict:
    """The deflated-Sharpe test of an idea's unseen-data 20-day block returns at ``n_trials`` ideas tried."""
    r = np.asarray(block_returns, float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 10 or r.std(ddof=1) == 0:
        return {"ok": False, "reason": f"only {t} usable blocks (need 10 or more)", "n_trials": int(n_trials),
                "periods": t}
    v = float(sr_var) if sr_var and sr_var > 0 else 1.0 / (t - 1)
    sr0 = expected_max_sharpe(max(int(n_trials), 1), v)
    dsr = probabilistic_sharpe(r, sr0)
    return {"ok": bool(np.isfinite(dsr) and dsr >= DSR_BAR), "deflated_sharpe": float(dsr), "bar": DSR_BAR,
            "luck_bar_sharpe_per_block": float(sr0), "sharpe_per_block": float(r.mean() / r.std(ddof=1)),
            "n_trials": int(n_trials), "periods": t, "sr_var": v}


@dataclass(frozen=True)
class Candidate:
    """An idea that may run as a challenger. ``rank(data, settings, as_of)`` returns the day's list in the ledger's
    ranking shape ({"top": [{"rank", "symbol", "close"}, ...], ...}) using only rows known at the close of
    ``as_of``, or None. ``evidence`` records the pre-declared test it passed (see ``eligible``)."""
    id: str
    markets: tuple
    rank: Callable[[dict, object, pd.Timestamp], dict | None]
    evidence: dict = field(default_factory=dict)
    note: str = ""


# Ideas that passed their pre-declared rule on unseen data. EMPTY today: no idea tried so far has passed (README,
# docs/VERDICT.md). Add one only with its plan file, its result file and its out-of-sample 20-day block returns.
CANDIDATES: dict[str, Candidate] = {}


def register(c: Candidate) -> Candidate:
    CANDIDATES[c.id] = c
    return c


def eligible(c: Candidate, ideas_tried: int, market: str | None = None) -> tuple[bool, list[str]]:
    """May ``c`` become a challenger? All must hold: a plan written before the run, the pre-declared rule passed on
    unseen data, the spent locked year not used, the market covered, and the deflated-Sharpe bar cleared at the
    running idea count."""
    ev, why = c.evidence or {}, []
    if not ev.get("plan"):
        why.append("no pre-declared plan file")
    if ev.get("plan_written_before_run") is not True:
        why.append("plan not recorded as written before the run")
    if ev.get("passed_pre_declared_rule") is not True:
        why.append("did not pass its pre-declared rule")
    if ev.get("unseen_data") is not True:
        why.append("not tested on unseen (out-of-sample) data")
    if ev.get("uses_locked_year") is not False:
        why.append("may use the spent locked year (never evidence)")
    if market is not None and market not in c.markets:
        why.append(f"not tested on {market}")
    bar = pass_bar(ev.get("block_returns") or [], ideas_tried, ev.get("trial_sharpe_var"))
    if not bar["ok"]:
        why.append(f"deflated Sharpe bar not cleared at {ideas_tried} ideas tried "
                   f"({bar.get('deflated_sharpe', bar.get('reason'))})")
    return not why, why
