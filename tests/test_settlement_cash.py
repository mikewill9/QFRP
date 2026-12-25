"""settlement_cash: written by hand by Michael (WORKBENCH_TODO.md, part E)."""

from __future__ import annotations

import pytest

from quantlab.backtest import settlement_cash


@pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason=">>> MICHAEL: delete this marker once settlement_cash is written",
)
def test_long_position_that_loses_30_percent():
    # 100 shares, last price 50, holders got 30% less than that: 35 a share.
    assert settlement_cash(100, 50.0, -0.30) == pytest.approx(3_500.0)
