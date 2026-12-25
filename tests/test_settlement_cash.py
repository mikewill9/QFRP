"""settlement_cash: written by hand by Michael (WORKBENCH_TODO.md, part E)."""

from __future__ import annotations

import pytest

from quantlab.backtest import settlement_cash


def test_long_position_that_loses_30_percent():
    # 100 shares, last price 50, holders got 30% less than that: 35 a share.
    assert settlement_cash(100, 50.0, -0.30) == pytest.approx(3_500.0)


def test_short_pays_full_price_in_a_buyout():
    # short 100 at last price 50, return 0.0 -> final price 50 -> pay 5,000
    assert settlement_cash(-100, 50.0, 0.0) == pytest.approx(-5000.0)


def test_short_pays_less_after_a_30_percent_drop():
    # short 100 at last price 50, return -0.3 -> final price 35 -> pay 3,500
    assert settlement_cash(-100, 50.0, -0.3) == pytest.approx(-3_500.0)
