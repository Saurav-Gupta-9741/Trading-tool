"""Position sizing for the paper portfolio (the simulator in ce.backtest.portfolio applies these)."""
from __future__ import annotations

import math


def shares_for_risk(equity: float, entry: float, stop: float, risk_per_trade: float = 0.01,
                    max_notional_frac: float = 0.20) -> int:
    dist = entry - stop
    if dist <= 0 or entry <= 0:
        return 0
    return int(math.floor(min(risk_per_trade * equity / dist, max_notional_frac * equity / entry)))
