"""Cost model. All backtests charge a round-trip cost; nothing is ever tested below the plan's 0.3% floor."""
from __future__ import annotations

PLAN_FLOOR = 0.003

# Rough Indian delivery-trade breakdown for a large-cap at a discount broker (fractions of trade value).
BREAKDOWN = {
    "stt_buy": 0.001, "stt_sell": 0.001,        # STT on delivery: 0.1% each side
    "stamp_buy": 0.00015,                        # stamp duty on buy
    "exchange_and_sebi": 0.00008,                # both sides, approx
    "gst_on_fees": 0.00002,                      # 18% GST on exchange fees (brokerage assumed 0)
    "slippage": 0.0015,                          # ~0.075% each side for Nifty-100 names
}


def round_trip_estimate() -> float:
    return sum(BREAKDOWN.values())


def check_cost(cost: float) -> float:
    if cost < PLAN_FLOOR:
        raise ValueError(f"cost {cost:.4%} is below the plan's 0.3% floor")
    return cost


def apply_cost(gross_return: float, cost: float) -> float:
    return gross_return - check_cost(cost)
