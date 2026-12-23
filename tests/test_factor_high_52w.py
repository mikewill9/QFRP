"""Example test for the factor Michael writes (WORKBENCH_TODO.md part B).

One example, written by Claude Code: the worked example from
WORKBENCH_TODO.md turned into a test. Michael adds at least two more
hand-computed tests (one of them should be a lookahead test).

xfail(strict) while the class is a stub. Once it works, pytest reports
XPASS(strict) as a FAILURE: delete the ``@pytest.mark.xfail`` line then.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.data import MarketDataset
from quantlab.research.factors.high_52w import FiftyTwoWeekHigh


def dataset_from_closes(closes: dict[str, list[float]]) -> MarketDataset:
    """A tiny market where only the closing prices matter."""
    n = len(next(iter(closes.values())))
    close = pd.DataFrame(closes, index=pd.bdate_range("2024-01-01", periods=n), dtype=float)
    return MarketDataset(
        open=close, high=close * 1.01, low=close * 0.99, close=close, volume=close * 0 + 1e6
    )


def test_hand_computed_three_bar_window():
    ds = dataset_from_closes({"AAA": [10, 12, 11, 9, 12], "BBB": [5, 5, 5, 5, 10]})
    scores = FiftyTwoWeekHigh(window=3).compute(ds)

    # AAA, window of 3 bars ending today (today included):
    #   bar 0, bar 1: fewer than 3 bars of history -> NaN (warm-up)
    #   bar 2: 11 / max(10, 12, 11) = 11/12
    #   bar 3:  9 / max(12, 11,  9) =  9/12
    #   bar 4: 12 / max(11,  9, 12) = 12/12
    expected_aaa = [np.nan, np.nan, 11 / 12, 9 / 12, 1.0]
    # BBB never falls below its own trailing high.
    expected_bbb = [np.nan, np.nan, 1.0, 1.0, 1.0]

    assert scores.shape == ds.close.shape
    np.testing.assert_allclose(scores["AAA"].to_numpy(), expected_aaa, equal_nan=True)
    np.testing.assert_allclose(scores["BBB"].to_numpy(), expected_bbb, equal_nan=True)

def test_future_prices_do_not_change_past_scores():
    original = dataset_from_closes({"AAA": [10, 12, 11, 9, 12]})
    changed = dataset_from_closes({"AAA": [10, 12, 11, 9, 50]})
    before = FiftyTwoWeekHigh(window=3).compute(original)
    after = FiftyTwoWeekHigh(window=3).compute(changed)
    pd.testing.assert_frame_equal(before.iloc[:4], after.iloc[:4])

def test_falling_stock_scores_by_hand():
    ds = dataset_from_closes({"AAA": [10, 9, 8, 7, 6]})
    scores = FiftyTwoWeekHigh(window=3).compute(ds)
    expected = [np.nan, np.nan, 8/10, 7/9, 6/8]
    np.testing.assert_allclose(scores["AAA"].to_numpy(), expected, equal_nan=True)