"""Kit: the results blackout counts real trading days from the price data's own calendar, not weekdays.

Decision day Fri 2024-01-05, window N = 2 trading days. Calendar: weekdays of Jan 2024 with Mon 2024-01-08 an
exchange holiday (absent from the data), so the next trading days are Tue 01-09 (1) and Wed 01-10 (2).
"""
import pandas as pd
import pytest

from ce.risk.filters import near_results, results_blackout

DECIDE = pd.Timestamp("2024-01-05")
HOLIDAY = pd.Timestamp("2024-01-08")
TRADING = pd.bdate_range("2024-01-01", "2024-01-31").drop(HOLIDAY)


def _cal(day):
    return pd.DataFrame({"symbol": ["ABC"], "date": [pd.Timestamp(day)]})


def _near(day, trading=TRADING, days=2, when=DECIDE):
    return near_results("ABC", when, _cal(day), days=days, trading_days=trading)


def test_holiday_inside_window_is_not_counted():
    # Wed 01-10 is 3 weekdays ahead (outside a weekday window) but only 2 trading days ahead (inside).
    assert _near("2024-01-10") is True
    assert near_results("ABC", DECIDE, _cal("2024-01-10"), days=2) is False  # no calendar: old weekday count


@pytest.mark.parametrize("days", [1, 2, 3])
def test_exactly_n_trading_days_in_n_plus_one_out(days):
    after = TRADING[TRADING > DECIDE]
    assert _near(after[days - 1], days=days) is True   # exactly N trading days away
    assert _near(after[days], days=days) is False      # N + 1 trading days away


def test_results_on_the_holiday_counts_as_next_trading_day():
    assert _near(HOLIDAY, days=1) is True              # rolls to Tue 01-09, 1 trading day away
    assert _near("2024-01-06", days=1) is True         # Saturday rolls to Tue 01-09 too


def test_same_day_and_past_results():
    assert _near(DECIDE) is True
    assert _near("2024-01-04") is False


def test_dates_beyond_the_calendar_end_count_business_days():
    short = TRADING[TRADING <= "2024-01-10"]           # data ends Wed 01-10; holiday on 01-08 still known
    when = pd.Timestamp("2024-01-09")
    # past the end: Thu 01-11 = 2, Fri 01-12 = 3, Mon 01-15 = 4 trading days from Tue 01-09
    assert _near("2024-01-11", trading=short, when=when) is True
    assert _near("2024-01-12", trading=short, when=when) is False
    assert _near("2024-01-12", trading=short, when=when, days=3) is True
    assert _near("2024-01-13", trading=short, when=when, days=3) is False   # Saturday rolls to Mon 01-15 (4)
    # decision on the last known day: everything ahead is business days (no future holidays assumed)
    assert _near("2024-01-12", trading=short, when=pd.Timestamp("2024-01-10")) is True
    assert _near("2024-01-15", trading=short, when=pd.Timestamp("2024-01-10")) is False
    # a holiday the data does not know about yet is counted as a day: no look-ahead past the calendar
    assert _near("2024-01-10", trading=TRADING[TRADING <= DECIDE]) is False


def test_vectorised_with_calendar_keeps_row_order_and_unsorted_duplicate_days():
    rows = pd.DataFrame({"symbol": ["A", "B", "A", "C"], "date": [DECIDE] * 4})
    cal = pd.DataFrame({"symbol": ["A", "B", "C"], "date": pd.to_datetime(["2024-01-10", "2024-01-11", "2024-01-03"])})
    td = pd.DatetimeIndex(list(TRADING[::-1]) + list(TRADING[:5]))   # shuffled, with repeats, as a panel's dates are
    assert results_blackout(rows, cal, 2, td).tolist() == [True, False, True, False]
    assert results_blackout(rows, cal, 2, pd.Series(td)).tolist() == [True, False, True, False]
