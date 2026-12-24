"""Print the experiment ledger (results/experiments/) as a table.

    python scripts/show_ledger.py                 # completed runs
    python scripts/show_ledger.py --hypothesis    # also show each hypothesis
    python scripts/show_ledger.py --all           # include failed/unfinished runs

Columns: date, name, factor, period, mode, n (shuffles), p (raw p-value),
adj_p (raw p times k, capped at 1), verdict, gross (Sharpe with no costs), 1x/2x/3x (Sharpe at those cost levels),
commit, dirty (were there uncommitted changes), sec (runtime), status.

k is the number of distinct hypotheses in the ledger, and what a p-value has
to be multiplied by before it is believed. adj_p and verdict use TODAY's k.
They are computed each time this prints and never stored, because every new
hypothesis changes them for the old runs too.

Verdicts: PASS, FAIL or INCONCLUSIVE for a full run; "screen" for a quick
run, which cannot confirm anything; "too few shuffles" when the run could
not have passed at today's k however good the factor is.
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
    completed = ledger_frame(tracker)
    k = count_ledger_hypotheses(completed)  # failed runs never count, even with --all
    shown = ledger_frame(tracker, include_unfinished=True) if args.all else completed
    print(format_ledger(shown, k=k, show_hypothesis=args.hypothesis))
    print(f"\n{len(completed)} completed run(s) in {LEDGER_ROOT}")
    print(f"k (distinct hypotheses): {k}")
    print("adj_p and verdict are computed now, at this k. They are not stored.")


if __name__ == "__main__":
    main()
