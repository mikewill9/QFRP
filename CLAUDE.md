# QFRP Claude Code Instructions

## Project Overview

QFRP is a Python quantitative finance research framework.

The goal is to build a serious research environment for:
- financial data analysis
- factor research
- signal generation
- portfolio construction
- backtesting
- risk analysis

This is not intended to be a "money printing bot."
The goal is learning, experimentation, and building a defensible quantitative research workflow.

---

## Important Rules

The repository is the source of truth.

Before making changes:
1. Inspect the existing code.
2. Read relevant documentation.
3. Understand current architecture.
4. Avoid unnecessary rewrites.

Do not replace working systems with new designs unless there is a clear reason.

---

## Development Workflow

Always follow this process:

1. Inspect current repository state.
2. Make focused changes.
3. Add or update tests.
4. Run the test suite.
5. Review changes.
6. Commit a stable checkpoint.

Avoid creating huge unreviewed changes.

---

## Architecture Principles

Prioritize:

- correctness over complexity
- clear interfaces
- realistic assumptions
- testing
- documentation

Avoid:

- unnecessary abstraction
- premature optimization
- adding features without research justification

---

## Quantitative Finance Standards

Be careful about:

- lookahead bias
- survivorship bias
- overfitting
- unrealistic transaction assumptions
- data quality problems

Document assumptions and limitations.

A simpler correct model is better than a complicated unreliable one.

---

## Current Development Stage

The current focus is the research workbench (checkpoints workbench-cp1 to
workbench-cp4, Dec 2026, all done): one command takes a small config file,
runs the backtest plus the permutation test, and logs the run permanently.

Checkpoint workbench-cp3 (Dec 2026) makes the backtester handle stocks that
stop trading. Part 1 (Claude Code) and Part 2 (Michael's `settlement_cash`)
are both done and merged.

Checkpoint workbench-cp4 (Dec 2026) makes the workbench ready for delisted
stocks. Part 1 (Claude Code) and Part 2 (Michael) are both done. Part 2 is
`drop_dead_scores` in `backtest/pipeline.py`, and a change to
`count_hypotheses` so that a different `delisting_return` is a different
hypothesis (WORKBENCH_TODO.md parts F and G). The branch still needs push,
review and merge to master.

- `scripts/run_experiment.py <config.toml>` and the logic behind it in
  `src/quantlab/backtest/workbench.py`
- the experiment ledger in `results/experiments/` (committed to git; it
  is the count of hypotheses tried, k)
- the factor registry (`src/quantlab/research/factors/registry.py`)

Michael is the only user. There is no web UI for the workbench.

A full run's shuffle count grows with k (`shuffles_for_full_run`). The
checkpoint after cp4 is not chosen yet; the candidates are in
docs/research_roadmap.md section 4.

Part of the workbench is Michael's own work and must stay that way. The
cp1 to cp4 parts are finished (WORKBENCH_TODO.md has the status, AI_USAGE.md records who did
which part): `count_hypotheses`, `min_shuffles_to_pass` and
`shuffles_for_full_run` in `analytics/significance.py`, `settlement_cash` in
`backtest/delisting.py`, `drop_dead_scores` in `backtest/pipeline.py`, the
`FiftyTwoWeekHigh` factor in
`research/factors/high_52w.py`, and his first experiment config,
`experiments/high_52w_2005_2024.toml`. Do not rewrite those bodies, their
test values, the config or its ledger entry, even partially. On any
hand-written work, if he is stuck, give one hint at a time.

Do not change without Michael asking:

- anything in `app/` (the Congressional App Challenge entry; its
  deadline was Oct 26, 2026)
- `results/permutations/` or any existing p-value
- the entries in `PRICE_FACTOR_BUILDERS` (names and parameters)

Every experiment run adds an entry to the ledger and raises k. Do not
run `scripts/run_experiment.py` on real data to "try something": use a
scratch `ExperimentTracker` root for timing or debugging.

Parked:

- portfolio construction
- EDGAR sentiment
- the asset-growth factor

See PROJECT_HANDOFF.md for the details.

---

## User Context

The developer is a high school student learning:

- Python
- quantitative finance
- software engineering

Explain important technical decisions.

Do not assume advanced knowledge.

When introducing complex concepts:
- explain what it does
- explain why it exists
- explain tradeoffs

The goal is not only to produce code, but to help the developer understand the system.