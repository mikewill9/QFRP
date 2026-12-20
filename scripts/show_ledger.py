"""Print the experiment ledger (results/experiments/) as a table.

    python scripts/show_ledger.py                 # completed runs
    python scripts/show_ledger.py --hypothesis    # also show each hypothesis
    python scripts/show_ledger.py --all           # include failed/unfinished runs

Columns: date, name, factor, period, mode, n (shuffles), p (raw p-value),
gross (Sharpe with no costs), 1x/2x/3x (Sharpe at those cost levels),
commit, dirty (were there uncommitted changes), sec (runtime), status.

The last line is k, the number of distinct hypotheses in the ledger. k is
what a p-value has to be multiplied by before it is believed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from quantlab.backtest.workbench import (
    LEDGER_SUBDIR,
    count_ledger_hypotheses,
    format_ledger,
    ledger_frame,
)
from quantlab.research.experiments import ExperimentTracker

LEDGER_ROOT = Path(__file__).resolve().parent.parent / LEDGER_SUBDIR


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hypothesis", action="store_true", help="add the hypothesis column")
    parser.add_argument("--all", action="store_true", help="include failed and unfinished runs")
    args = parser.parse_args(argv)

    tracker = ExperimentTracker(LEDGER_ROOT)
    print(format_ledger(ledger_frame(tracker, include_unfinished=args.all), show_hypothesis=args.hypothesis))
    completed = ledger_frame(tracker)
    k = count_ledger_hypotheses(completed)
    k_text = "not available (count_hypotheses is not written yet: WORKBENCH_TODO.md part A1)" if k is None else str(k)
    print(f"\n{len(completed)} completed run(s) in {LEDGER_ROOT}")
    print(f"k (distinct hypotheses): {k_text}")


if __name__ == "__main__":
    main()
