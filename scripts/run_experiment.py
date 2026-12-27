"""Run one experiment from a config file and log it in the ledger.

    QUANTLAB_CACHE_DIR=~/.quantlab/cache_2004_2024 \\
        python scripts/run_experiment.py experiments/my_idea.toml

The config is a small TOML file (see experiments/TEMPLATE.toml):

    name       = "my_idea"            # ledger name: letters, digits, _ - .
    factor     = "st_reversal"        # a registered factor name
    period     = "2015_2019"          # OR  start = "2012-01-01" and end = "2016-12-31"
    mode       = "quick"              # "quick" = 200 shuffles, "full" = grows with k
    hypothesis = "One sentence: what I expect to see, and why."

Two more fields, delisting_return and delisting_side_checks, are only for data
with delisted stocks. The real price cache has none, so this script passes none
and refuses a config that has them.

What happens: the real long/short backtest runs with no costs (gross) and
at 1x/2x/3x costs, then the shuffled backtests run with no costs, and the
p-value compares gross with gross. The run is written to
results/experiments/ (committed to git, so the count of hypotheses tried
follows the repo between machines).

A config without a hypothesis is refused. A quick run prints
"SCREEN ONLY, cannot confirm" and never a PASS. A full run's shuffle count
comes from shuffles_for_full_run(k) and is printed before the run starts;
k is the number of hypotheses in the ledger, this one included. If a full
run of the same hypothesis is already logged, that is printed first too.

This script never downloads prices. If the local cache does not cover
2004-2024 it stops and prints the command to rerun.

This file is only the command-line wrapper; the logic is
quantlab.backtest.workbench.run_experiment.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from quantlab.backtest.permutation import check_cache_complete, load_warm_dataset
from quantlab.backtest.workbench import (
    LEDGER_SUBDIR,
    cache_error_message,
    format_report,
    load_config,
    run_experiment,
)
from quantlab.exceptions import CacheIncompleteError, ConfigError
from quantlab.research.experiments import ExperimentTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
LEDGER_ROOT = REPO_ROOT / LEDGER_SUBDIR


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path, help="path to the experiment's TOML config")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 1) - 2),
        help="processes to spread the shuffles over (default: all cores but 2); "
        "the results are identical for any value",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Config first: a missing hypothesis should stop the run before anything else.
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        sys.exit(f"config error: {exc}")
    try:
        check_cache_complete()
    except CacheIncompleteError as exc:
        sys.exit(cache_error_message(exc, f"python scripts/run_experiment.py {args.config}"))
    dataset = load_warm_dataset()
    tracker = ExperimentTracker(LEDGER_ROOT)
    try:
        result = run_experiment(
            config, dataset, tracker, workers=args.workers, repo_dir=REPO_ROOT, echo=print
        )
    except ConfigError as exc:
        sys.exit(f"config error: {exc}")
    print()
    print(format_report(result))
    print(f"\nLogged to {LEDGER_ROOT / config.name / result.run_id}")


if __name__ == "__main__":
    main()
