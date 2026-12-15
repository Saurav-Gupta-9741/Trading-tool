import pytest

from ce.backtest.costs import PLAN_FLOOR, check_cost, round_trip_estimate
from ce.config import SETTINGS


def test_cost_floor_enforced():
    with pytest.raises(Exception):
        check_cost(0.001)
    check_cost(PLAN_FLOOR)


def test_default_cost_at_least_plan():
    assert SETTINGS.cost_round_trip >= 0.003
    assert 0.003 <= round_trip_estimate() <= 0.006
    assert min(SETTINGS.cost_sensitivity) >= 0.003
