"""Tests for the three workbench functions in analytics/significance.py.

count_hypotheses and min_shuffles_to_pass (WORKBENCH_TODO.md part A): the
first two tests, one per function, were written by Claude Code. Each is
the worked example from WORKBENCH_TODO.md turned into a test. The next
four are Michael's: skeletons from Claude chat, values worked out by hand.

shuffles_for_full_run (part D): the k = 56 test was written by Claude
Code. The next two are Michael's, adapted from his own earlier tests with
guidance from Claude chat.

count_hypotheses and delisting_return (part G): the first of the last two
tests was written by Claude Code. The blanks test is Michael's: case and
skeleton from Claude chat, values and expected count from Michael. The
blank-column line in two of the older tests came from Claude chat.
AI_USAGE.md has the details.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.analytics.significance import (
    count_hypotheses,
    min_shuffles_to_pass,
    shuffles_for_full_run,
)

MOMENTUM = '{"lookback": 252, "min_history": 253, "skip": 21}'
REVERSAL = '{"lookback": 5, "min_history": 6}'


def test_quick_and_full_run_of_the_same_config_count_once():
    runs = pd.DataFrame(
        [
            # factor,       factor_params, start,        end,          mode
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", "quick"),
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", "full"),  # same idea, bigger run
            ("momentum", MOMENTUM, "2020-01-01", "2024-12-31", "full"),  # different dates
            ("st_reversal", REVERSAL, "2015-01-01", "2019-12-31", "quick"),  # different factor
        ],
        columns=["factor", "factor_params", "start", "end", "mode"],
    )
    runs["delisting_return"] = np.nan  # blank: no delisting assumption
    assert count_hypotheses(runs) == 3


def test_one_hypothesis_needs_twenty_shuffles():
    # k = 1, alpha = 0.05. Best possible p with n shuffles is 1 / (n + 1):
    #   n = 19 -> 1/20 = 0.0500, NOT below 0.05
    #   n = 20 -> 1/21 = 0.0476, below 0.05
    assert min_shuffles_to_pass(1, alpha=0.05) == 20


def test_empty_ledger_has_no_hypotheses():
    runs = pd.DataFrame(columns=["factor", "factor_params", "start", "end", "mode"])
    assert count_hypotheses(runs) == 0


def test_different_params_are_different_hypotheses():
    runs = pd.DataFrame(
        [
            ("momentum", '{"lookback": 252}', "2015-01-01", "2019-12-31", "full"),
            ("momentum", '{"lookback": 253}', "2015-01-01", "2019-12-31", "full"),
        ],
        columns=["factor", "factor_params", "start", "end", "mode"],
    )
    runs["delisting_return"] = np.nan  # blank: no delisting assumption
    assert count_hypotheses(runs) == 2


def test_three_hypotheses_need_sixty_shuffles():
    # n = 59 -> 3/60 = 0.0500, NOT below 0.05
    # n = 60 -> 3/61 = 0.0492, below 0.05
    assert min_shuffles_to_pass(3, alpha=0.05) == 60


def test_bad_inputs_raise():
    with pytest.raises(ValueError, match="k must be at least 1"):
        min_shuffles_to_pass(0, alpha=0.05)
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        min_shuffles_to_pass(1, alpha=0)


def test_full_run_at_56_hypotheses_does_11200_shuffles():
    # k = 56: the minimum needed to pass is 1,120, and 10 times that is 11,200.
    assert shuffles_for_full_run(56) == 11_200


def test_small_k_uses_the_2000_floor():
    # k = 5, min shuffles = 100, * 10 = 1000, 1000<2000 -> 2000 shuffles
    assert shuffles_for_full_run(5) == 2000


def test_bad_inputs_raise_shuffles():
    with pytest.raises(ValueError, match="k must be at least 1"):
        shuffles_for_full_run(0)


# Checkpoint workbench-cp4, part G. This example test was written by Claude Code,
# the blanks test after it by Michael (skeleton from Claude chat).
def test_a_different_delisting_return_is_a_different_hypothesis():
    # The same test three times: assuming -30%, assuming worthless, and -30% again.
    runs = pd.DataFrame(
        [
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", -0.3, "quick"),
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", -1.0, "full"),
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", -0.3, "full"),
        ],
        columns=["factor", "factor_params", "start", "end", "delisting_return", "mode"],
    )
    assert count_hypotheses(runs) == 2


def test_blank_matches_blank_but_not_zero():
    runs = pd.DataFrame(
        [
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", np.nan, "quick"),  # no assumption
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", np.nan, "full"),  # no assumption
            ("momentum", MOMENTUM, "2015-01-01", "2019-12-31", 0, "full"),  # got the full last price
        ],
        columns=["factor", "factor_params", "start", "end", "delisting_return", "mode"],
    )
    assert count_hypotheses(runs) == 2
