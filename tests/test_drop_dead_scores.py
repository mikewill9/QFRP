"""Tests for drop_dead_scores (WORKBENCH_TODO.md, part F).

The first test was written by Claude Code: the worked example from
WORKBENCH_TODO.md. The halt test is Michael's: case and skeleton from Claude
chat, scores and expected values from Michael. AI_USAGE.md has the details.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.backtest.pipeline import drop_dead_scores


def test_a_dead_stock_has_no_score_after_its_last_trading_day():
    days = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06"])
    # DEAD last trades on January 4, but the factor goes on scoring it.
    close = pd.DataFrame({"DEAD": [50.0, 40.0, np.nan, np.nan], "LIVE": [10.0, 11.0, 12.0, 13.0]}, days)
    scores = pd.DataFrame({"DEAD": [0.5, 0.7, 0.9, 0.8], "LIVE": [0.1, 0.2, 0.3, 0.4]}, days)
    expected = pd.DataFrame(
        {"DEAD": [0.5, 0.7, np.nan, np.nan], "LIVE": [0.1, 0.2, 0.3, 0.4]}, days
    )
    pd.testing.assert_frame_equal(drop_dead_scores(scores, close), expected)




def test_a_halted_stock_gets_its_score_back():
    days = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05"])
    close = pd.DataFrame({"HALT": [20.0, np.nan, 22.0]}, days)
    scores = pd.DataFrame({"HALT": [0.1, 0.2, 0.3]}, days)
    expected = pd.DataFrame({"HALT": [0.1, np.nan, 0.3]}, days)
    pd.testing.assert_frame_equal(drop_dead_scores(scores, close), expected)
