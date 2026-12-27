"""drop_dead_scores: written by hand by Michael (WORKBENCH_TODO.md, part F)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.pipeline import drop_dead_scores


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=">>> MICHAEL: delete this marker once drop_dead_scores is written",
)
def test_a_dead_stock_has_no_score_after_its_last_trading_day():
    days = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06"])
    # DEAD last trades on January 4, but the factor goes on scoring it.
    close = pd.DataFrame({"DEAD": [50.0, 40.0, np.nan, np.nan], "LIVE": [10.0, 11.0, 12.0, 13.0]}, days)
    scores = pd.DataFrame({"DEAD": [0.5, 0.7, 0.9, 0.8], "LIVE": [0.1, 0.2, 0.3, 0.4]}, days)
    expected = pd.DataFrame(
        {"DEAD": [0.5, 0.7, np.nan, np.nan], "LIVE": [0.1, 0.2, 0.3, 0.4]}, days
    )
    pd.testing.assert_frame_equal(drop_dead_scores(scores, close), expected)
