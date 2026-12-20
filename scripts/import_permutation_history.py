"""Add the existing permutation results to the experiment ledger as history.

    python scripts/import_permutation_history.py

Imports every JSON in results/permutations/ (the 50 shipped with the app)
plus any roll_spread_*.json in outputs/permutations/ (machine-local; the
runner computed them but the app hides that factor). The result files are
only read, never changed.

Those runs happened before the ledger existed, but each one was a
hypothesis that got tested, so each one counts toward k. Their hypothesis
text is marked as not recorded.

Safe to repeat: files already imported are skipped.
"""

from __future__ import annotations

from pathlib import Path

from quantlab.backtest.workbench import LEDGER_SUBDIR, import_permutation_results
from quantlab.research.experiments import ExperimentTracker

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    shipped = sorted((REPO_ROOT / "results" / "permutations").glob("*.json"))
    roll_spread = sorted((REPO_ROOT / "outputs" / "permutations").glob("roll_spread_*.json"))
    tracker = ExperimentTracker(REPO_ROOT / LEDGER_SUBDIR)
    imported, skipped = import_permutation_results(tracker, [*shipped, *roll_spread], repo_dir=REPO_ROOT)
    print(
        f"found {len(shipped)} file(s) in results/permutations and {len(roll_spread)} "
        f"roll_spread file(s) in outputs/permutations"
    )
    print(f"imported {imported}, skipped {skipped} already in the ledger ({tracker.root})")


if __name__ == "__main__":
    main()
