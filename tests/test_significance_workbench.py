"""Example tests for the two functions Michael writes (WORKBENCH_TODO.md part A).

One example per function, written by Claude Code. Each is the worked
example from WORKBENCH_TODO.md turned into a test. Michael adds at least
two more hand-computed tests per function.

Each test is xfail(strict) while its function is a stub. The moment the
function works, pytest reports XPASS(strict) as a FAILURE: that is the
signal to delete the ``@pytest.mark.xfail`` line above that test.
"""

from __future__ import annotations

import pandas as pd
import pytest

from quantlab.analytics.significance import count_hypotheses, min_shuffles_to_pass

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
    assert count_hypotheses(runs) == 3


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason=">>> MICHAEL: delete this line once min_shuffles_to_pass is written")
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
    assert count_hypotheses(runs) == 2