"""Research workbench: one config file in, one logged experiment out.

``run_experiment`` takes a small config (which factor, which dates, quick or
full, and the hypothesis being tested), runs the real backtest plus the
permutation test, and records the run in a ledger that is committed to git.
``scripts/run_experiment.py`` is a thin command-line wrapper around it.

Why a ledger: a backtest that "passes" after twenty tries is not the same
evidence as one that passes on the first. The honest p-value has to be
adjusted for how many hypotheses were tried (k), and k is only known if
every run is written down. The ledger is that record.

Rules this module enforces:

- **A hypothesis is required.** A config without one is refused, so the
  prediction is written down before the result is seen.
- **Significance is gross vs gross**, exactly as in
  ``scripts/run_permutations.py`` (see ``quantlab.backtest.permutation``).
  Costs are reported separately as Sharpe at 1x/2x/3x.
- **Quick runs are a screen.** 200 shuffles is enough to see that an idea
  is hopeless, not enough to confirm one. A quick run never prints a PASS.
- **No downloads.** The dataset is passed in (tests pass the synthetic
  market); the script loads real prices from the local cache only.

Seeds: a full run uses the same seed recipe as ``run_permutations.py``, so a
full run of a shipped (factor, period) reproduces its shipped p-value. A
quick run uses a separate seed stream, so a later full run of the same
config is checked against shuffles the screen never saw.

Lives in ``backtest`` (docs/architecture.md layering): it imports
``research`` (factor registry, ExperimentTracker), ``analytics`` and the
rest of ``backtest``.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantlab.analytics import significance
from quantlab.backtest.permutation import (
    COST_MULTIPLIERS,
    DEFAULT_BASE_SEED,
    PERIODS,
    config_entropy,
    null_distribution,
    rebalance_dates,
)
from quantlab.backtest.pipeline import PRICE_FACTOR_BUILDERS, normalization, run_ls_backtest
from quantlab.data.dataset import MarketDataset
from quantlab.exceptions import BacktestError, CacheIncompleteError, ConfigError
from quantlab.research.experiments import ExperimentTracker
from quantlab.research.factors.base import Factor
from quantlab.research.factors.registry import build_factor

__all__ = [
    "FAIL_ABOVE",
    "LEDGER_COLUMNS",
    "LEDGER_SUBDIR",
    "MODE_SHUFFLES",
    "PASS_BELOW",
    "SCREEN_ONLY",
    "ExperimentConfig",
    "ExperimentResult",
    "cache_error_message",
    "count_ledger_hypotheses",
    "format_ledger",
    "format_report",
    "git_state",
    "import_permutation_results",
    "ledger_frame",
    "load_config",
    "parse_config",
    "run_experiment",
]

# Shuffles per mode. Quick is a screen; full matches the shipped app results.
MODE_SHUFFLES: dict[str, int] = {"quick": 200, "full": 2000}

# Verdict bands on the Bonferroni-adjusted p-value. Same numbers as
# app/api.py (the package cannot import the app; a test keeps them equal).
PASS_BELOW = 0.05
FAIL_ABOVE = 0.20

SCREEN_ONLY = "SCREEN ONLY, cannot confirm"
NO_VERDICT = "NO VERDICT"

# The ledger lives inside the repo (and is committed) so the count of
# hypotheses tried follows the code between machines.
LEDGER_SUBDIR = Path("results") / "experiments"

UNRECORDED_HYPOTHESIS = "(not recorded: run before the ledger existed)"

CONFIG_FIELDS = ("name", "factor", "period", "start", "end", "mode", "hypothesis")

LEDGER_COLUMNS = [
    "date",
    "name",
    "factor",
    "factor_params",
    "period",
    "start",
    "end",
    "mode",
    "n_shuffles",
    "p_value",
    "sharpe_gross",
    "sharpe_1x",
    "sharpe_2x",
    "sharpe_3x",
    "git_commit",
    "git_dirty",
    "seconds",
    "status",
    "source",
    "hypothesis",
    "run_id",
]

_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment, validated. Build with :func:`parse_config`.

    ``period`` is the named period key when the window is one of ``PERIODS``
    (also when it was written as matching start/end dates), otherwise
    ``"{start}_{end}"``.
    """

    name: str
    factor: str
    start: str
    end: str
    period: str
    mode: str
    hypothesis: str

    @property
    def n_shuffles(self) -> int:
        return MODE_SHUFFLES[self.mode]


def _required_text(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"config field {key!r} is required and must be non-empty text")
    return value.strip()


def _iso_date(value: Any, key: str) -> str:
    """Accept "YYYY-MM-DD" text or a TOML date; return "YYYY-MM-DD"."""
    if isinstance(value, date):  # TOML dates (and datetimes) arrive as objects
        return value.isoformat()[:10]
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()).isoformat()
        except ValueError as exc:
            raise ConfigError(f"config field {key!r} must be a YYYY-MM-DD date, got {value!r}") from exc
    raise ConfigError(f"config field {key!r} must be a YYYY-MM-DD date, got {value!r}")


def parse_config(raw: Mapping[str, Any]) -> ExperimentConfig:
    """Validate a config mapping (the parsed TOML) into an ExperimentConfig.

    Raises ConfigError on anything missing, unknown or contradictory. In
    particular a missing or blank ``hypothesis`` refuses the run.
    """
    unknown = sorted(set(raw) - set(CONFIG_FIELDS))
    if unknown:
        raise ConfigError(f"unknown config field(s) {unknown}; allowed: {list(CONFIG_FIELDS)}")

    hypothesis = raw.get("hypothesis")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ConfigError(
            "refusing to run: 'hypothesis' is required. Write, in a sentence, what you "
            "expect to see and why, BEFORE running. A result with no prior prediction "
            "cannot be told apart from a lucky find."
        )

    name = _required_text(raw, "name")
    if not _NAME_PATTERN.fullmatch(name):
        raise ConfigError(
            f"config field 'name' may contain letters, digits, '_', '-' and '.', got {name!r}"
        )
    factor = _required_text(raw, "factor")
    mode = _required_text(raw, "mode")
    if mode not in MODE_SHUFFLES:
        raise ConfigError(f"config field 'mode' must be one of {list(MODE_SHUFFLES)}, got {mode!r}")

    has_period = "period" in raw
    has_dates = "start" in raw or "end" in raw
    if has_period == has_dates:
        raise ConfigError("give either 'period' or both 'start' and 'end' (not both, not neither)")
    if has_period:
        period = _required_text(raw, "period")
        if period not in PERIODS:
            raise ConfigError(f"unknown period {period!r}; named periods: {list(PERIODS)}")
        start, end = PERIODS[period]
    else:
        if "start" not in raw or "end" not in raw:
            raise ConfigError("'start' and 'end' must be given together")
        start, end = _iso_date(raw["start"], "start"), _iso_date(raw["end"], "end")
        if start >= end:
            raise ConfigError(f"'start' ({start}) must be before 'end' ({end})")
        # The same window always gets the same label, however it was written.
        named = [key for key, window in PERIODS.items() if window == (start, end)]
        period = named[0] if named else f"{start}_{end}"

    return ExperimentConfig(
        name=name,
        factor=factor,
        start=start,
        end=end,
        period=period,
        mode=mode,
        hypothesis=hypothesis.strip(),
    )


def load_config(path: Path | str) -> ExperimentConfig:
    """Read and validate a TOML experiment config."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    return parse_config(raw)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def git_state(
    repo_dir: Path | str | None, exclude: Path | str | None = None
) -> tuple[str | None, bool | None]:
    """(commit hash, has-uncommitted-changes) for ``repo_dir``.

    ``exclude`` is left out of the dirty check: the ledger directory is
    passed here, because logging a run adds files to it and would otherwise
    mark every later run dirty. Returns ``(None, None)`` when ``repo_dir``
    is None or not a git checkout; the caller reports that as unknown.
    """
    if repo_dir is None:
        return None, None
    repo = Path(repo_dir).resolve()
    status_cmd = ["git", "status", "--porcelain", "--", "."]
    if exclude is not None:
        try:
            relative = Path(exclude).resolve().relative_to(repo)
        except ValueError:  # the ledger is outside this checkout: nothing to exclude
            relative = None
        if relative is not None:
            status_cmd.append(f":(exclude){relative.as_posix()}")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            status_cmd, cwd=repo, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status.strip())


def _factor_params_text(factor: Factor) -> str:
    """The factor's parameters as canonical JSON text (sorted keys).

    Logged with every run, because the same factor name with a different
    window is a different hypothesis.
    """
    return json.dumps(factor.params, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------
def ledger_frame(tracker: ExperimentTracker, *, include_unfinished: bool = False) -> pd.DataFrame:
    """The ledger as a table: one row per run, columns ``LEDGER_COLUMNS``.

    By default only completed runs are returned (a run that crashed never
    produced a p-value, so nobody saw a result from it). ``date`` is when
    the run happened: the original timestamp for imported history, else the
    time it was logged.
    """
    raw = tracker.runs()
    if raw.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    frame = raw.rename(
        columns=lambda c: c.split(".", 1)[1] if c.startswith(("config.", "metric.")) else c
    )
    when = frame["created_utc"]
    if "original_created_utc" in frame:
        when = frame["original_created_utc"].where(frame["original_created_utc"].notna(), when)
    frame = frame.assign(date=when).reindex(columns=LEDGER_COLUMNS)
    if not include_unfinished:
        frame = frame[frame["status"] == "completed"]
    return frame.sort_values(["date", "run_id"]).reset_index(drop=True)


def count_ledger_hypotheses(runs: pd.DataFrame) -> int | None:
    """``count_hypotheses(runs)``, or None while that function is still a stub."""
    try:
        k = significance.count_hypotheses(runs)
    except NotImplementedError:
        return None
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
        raise BacktestError(f"count_hypotheses must return a non-negative integer, got {k!r}")
    return int(k)


def import_permutation_results(
    tracker: ExperimentTracker, paths: Iterable[Path | str], *, repo_dir: Path | str
) -> tuple[int, int]:
    """Add ``run_permutations.py`` result JSONs to the ledger as history.

    Each file becomes one completed run carrying its original numbers,
    commit and timestamp, with the hypothesis marked as not recorded. Files
    already imported (matched by their path inside the repo) are skipped,
    so the import can be repeated safely. Returns ``(imported, skipped)``.
    """
    repo = Path(repo_dir).resolve()
    existing = tracker.runs()
    already = set(existing["config.source_file"].dropna()) if "config.source_file" in existing else set()
    imported = skipped = 0
    for path in sorted(Path(p).resolve() for p in paths):
        try:
            source_file = path.relative_to(repo).as_posix()
        except ValueError as exc:
            raise ConfigError(f"{path} is not inside the repository {repo}") from exc
        if source_file in already:
            skipped += 1
            continue
        record = json.loads(path.read_text())
        factor = record["factor"]
        if factor not in PRICE_FACTOR_BUILDERS:
            raise ConfigError(f"{source_file}: factor {factor!r} is not in PRICE_FACTOR_BUILDERS")
        n = int(record["n_shuffles"])
        provenance = record.get("provenance", {})
        run = tracker.start_run(
            f"{factor}_{record['period']}",
            {
                "name": f"{factor}_{record['period']}",
                "factor": factor,
                # These files predate parameter logging; the catalog's names
                # and parameters have not changed since they were made.
                "factor_params": _factor_params_text(PRICE_FACTOR_BUILDERS[factor]()),
                "period": record["period"],
                "start": record["start"],
                "end": record["end"],
                "mode": next((m for m, count in MODE_SHUFFLES.items() if count == n), "custom"),
                "n_shuffles": n,
                "hypothesis": UNRECORDED_HYPOTHESIS,
                "base_seed": record["base_seed"],
                "git_commit": provenance.get("git_commit"),
                "n_symbols": record.get("settings", {}).get("n_tickers"),
                "source": "import",
                "source_file": source_file,
                "original_created_utc": provenance.get("created_utc"),
            },
        )
        metrics = {
            "p_value": record["p_value"],
            "n_dropped": record["n_dropped"],
            "sharpe_gross": record["sharpe_gross"],
            "sharpe_1x": record["sharpe_1x"],
            "sharpe_2x": record["sharpe_2x"],
            "sharpe_3x": record["sharpe_3x"],
            "seconds": provenance.get("seconds"),
        }
        run.log_metrics({k: math.nan if v is None else v for k, v in metrics.items()})
        run.finish()
        imported += 1
    return imported, skipped


def _cell(value: Any, fmt: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return format(value, fmt)


def format_ledger(frame: pd.DataFrame, *, show_hypothesis: bool = False) -> str:
    """The ledger as a plain-text table (input: :func:`ledger_frame`)."""
    if frame.empty:
        return "ledger is empty"
    table = pd.DataFrame(
        {
            "date": [str(d)[:10] for d in frame["date"]],
            "name": frame["name"].astype(str),
            "factor": frame["factor"].astype(str),
            "period": frame["period"].astype(str),
            "mode": frame["mode"].astype(str),
            "n": [_cell(v, ".0f") for v in frame["n_shuffles"]],
            "p": [_cell(v, ".4f") for v in frame["p_value"]],
            "gross": [_cell(v, ".2f") for v in frame["sharpe_gross"]],
            "1x": [_cell(v, ".2f") for v in frame["sharpe_1x"]],
            "2x": [_cell(v, ".2f") for v in frame["sharpe_2x"]],
            "3x": [_cell(v, ".2f") for v in frame["sharpe_3x"]],
            "commit": [str(c)[:7] if isinstance(c, str) else "-" for c in frame["git_commit"]],
            "dirty": [
                "-" if not isinstance(d, bool | np.bool_) else ("yes" if d else "no")
                for d in frame["git_dirty"]
            ],
            "sec": [_cell(v, ".0f") for v in frame["seconds"]],
            "status": frame["status"].astype(str),
        }
    )
    if show_hypothesis:
        table["hypothesis"] = frame["hypothesis"].astype(str).to_numpy()
    # Plain left-aligned columns, two spaces apart.
    widths = {col: max(len(col), *(len(v) for v in table[col])) for col in table.columns}
    rows = [list(table.columns), *table.to_numpy().tolist()]
    return "\n".join(
        "  ".join(str(v).ljust(widths[col]) for col, v in zip(table.columns, row, strict=True)).rstrip()
        for row in rows
    )


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentResult:
    """What one experiment produced. ``format_report`` turns it into text."""

    config: ExperimentConfig
    run_id: str
    factor_params: str
    n_shuffles: int
    n_dropped: int
    n_symbols: int
    n_rebalance_dates: int
    p_value: float
    sharpe_gross: float
    sharpe_costed: dict[float, float]
    null_sharpes: np.ndarray
    k: int | None
    min_shuffles: int | None
    adjusted_p: float | None
    verdict: str
    git_commit: str | None
    git_dirty: bool | None
    workers: int
    seconds: float
    warnings: list[str] = field(default_factory=list)


def _window(dataset: MarketDataset, config: ExperimentConfig, factor: Factor) -> MarketDataset:
    """The dataset trimmed to the config's window, or a ConfigError."""
    index = dataset.index
    start, end = pd.Timestamp(config.start), pd.Timestamp(config.end)
    if start < index[0] or end > index[-1]:
        raise ConfigError(
            f"window {config.start}..{config.end} is outside the available prices "
            f"({index[0].date()}..{index[-1].date()}); the runner never downloads or extends data"
        )
    ds = dataset.between(config.start, config.end)
    if ds.n_periods == 0:
        raise ConfigError(f"no trading days between {config.start} and {config.end}")
    warmup_bars = int(index.get_loc(ds.index[0])) + 1  # bars up to and including day one
    if warmup_bars < factor.min_history:
        raise ConfigError(
            f"factor {config.factor!r} needs {factor.min_history} bars of history before its "
            f"first score, but only {warmup_bars} exist up to {ds.index[0].date()}. Start the "
            "window later; otherwise the first part of the test would silently have no scores."
        )
    return ds


def _multiple_testing(
    tracker: ExperimentTracker, candidate: dict[str, Any]
) -> tuple[int | None, int | None]:
    """(k including this run, shuffles needed to pass at that k).

    Both come from the functions Michael writes in analytics/significance.py.
    Each is None while its function is still a stub; without k no verdict
    can be given.
    """
    rows = [*ledger_frame(tracker).to_dict("records"), candidate]
    runs = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    k = count_ledger_hypotheses(runs)
    if k is None:
        return None, None
    if k < 1:
        raise BacktestError(f"count_hypotheses returned {k} for a ledger that includes this run")
    try:
        needed = significance.min_shuffles_to_pass(k, PASS_BELOW)
    except NotImplementedError:
        return k, None
    if isinstance(needed, bool) or not isinstance(needed, int | np.integer) or needed < 1:
        raise BacktestError(f"min_shuffles_to_pass must return a positive integer, got {needed!r}")
    return k, int(needed)


def _verdict(mode: str, p_value: float, k: int | None) -> tuple[str, float | None]:
    if mode != "full":
        return SCREEN_ONLY, None  # a screen never confirms, whatever its p-value
    if k is None:
        return NO_VERDICT, None
    adjusted = significance.bonferroni_adjust(p_value, k)
    if adjusted < PASS_BELOW:
        return "PASS", adjusted
    if adjusted > FAIL_ABOVE:
        return "FAIL", adjusted
    return "INCONCLUSIVE", adjusted


def run_experiment(
    config: ExperimentConfig,
    dataset: MarketDataset,
    tracker: ExperimentTracker,
    *,
    workers: int = 1,
    base_seed: int = DEFAULT_BASE_SEED,
    repo_dir: Path | str | None = None,
    echo: Callable[[str], None] | None = None,
) -> ExperimentResult:
    """Run one experiment on ``dataset`` and log it through ``tracker``.

    ``dataset`` is the full price history (warm-up included); the factor is
    computed on all of it and then trimmed to the config's window, so a date
    gets the same score whatever window is tested. ``workers`` spreads the
    shuffles over processes without changing any number. ``repo_dir`` is the
    git checkout whose commit and dirty flag are logged. ``echo`` receives
    progress lines before the long part starts (the script passes ``print``).

    Config problems (unknown factor, window outside the data, not enough
    warm-up) raise before anything is logged. Once the backtests start the
    run is in the ledger, and is marked "failed" if they do not finish.
    """
    say = echo if echo is not None else (lambda _line: None)
    t0 = time.perf_counter()
    n = config.n_shuffles
    factor = build_factor(config.factor)
    params = _factor_params_text(factor)
    ds = _window(dataset, config, factor)

    # Factor on the full history, then trimmed (same as run_permutations.py).
    zscores = normalization().transform(factor.compute(dataset)).loc[ds.index]
    n_rebalances = len(rebalance_dates(zscores))
    if n_rebalances == 0:
        raise ConfigError(
            f"factor {config.factor!r} has fewer than 3 valid scores on every day of "
            f"{config.start}..{config.end}, so there is nothing to trade"
        )

    warnings: list[str] = []
    commit, dirty = git_state(repo_dir, exclude=tracker.root)
    if commit is None:
        warnings.append("git commit unknown (not run from a git checkout)")
    elif dirty:
        warnings.append(
            "uncommitted changes in the working tree: this run cannot be reproduced "
            "from its logged commit"
        )

    run_config: dict[str, Any] = {
        "name": config.name,
        "factor": config.factor,
        "factor_params": params,
        "period": config.period,
        "start": config.start,
        "end": config.end,
        "mode": config.mode,
        "n_shuffles": n,
        "hypothesis": config.hypothesis,
        "base_seed": base_seed,
        "git_commit": commit,
        "git_dirty": dirty,
        "n_symbols": ds.n_symbols,
        "source": "workbench",
    }
    k, needed = _multiple_testing(tracker, run_config)
    if k is None:
        warnings.append(
            "count_hypotheses is not written yet (WORKBENCH_TODO.md part A1): "
            "k is unknown, so no verdict can be given"
        )
    elif needed is None:
        warnings.append(
            "min_shuffles_to_pass is not written yet (WORKBENCH_TODO.md part A2): "
            f"cannot check whether {n} shuffles are enough to pass at k={k}"
        )
    elif n < needed:
        warnings.append(
            f"{n} shuffles can never reach significance at k={k}: the best possible "
            f"adjusted p is {k}/{n + 1} = {k / (n + 1):.4f}; at least {needed} shuffles are needed"
        )

    # A quick run draws from its own seed stream (see the module docstring).
    seed_label = config.period if config.mode == "full" else f"{config.period}|{config.mode}"
    entropy = config_entropy(base_seed, config.factor, seed_label)

    run = tracker.start_run(config.name, run_config)
    say(
        f"{config.name}: {config.factor} {config.start}..{config.end}, {config.mode} "
        f"({n} shuffles, {workers} worker(s)), run {run.run_id}"
    )
    for warning in warnings:
        say(f"WARNING: {warning}")
    try:
        sharpe_gross = float(run_ls_backtest(zscores, ds, frictionless=True).summary()["sharpe"])
        costed = {
            m: float(run_ls_backtest(zscores, ds, cost_multiplier=m).summary()["sharpe"])
            for m in COST_MULTIPLIERS
        }
        null_sharpes, _ = null_distribution(zscores, ds, entropy, n, workers=workers)
        p_value, n_dropped = significance.permutation_pvalue(sharpe_gross, null_sharpes)
        p_value = float(p_value)
        seconds = time.perf_counter() - t0
        run.log_metrics(
            {
                "p_value": p_value,
                "n_dropped": n_dropped,
                "sharpe_gross": sharpe_gross,
                **{f"sharpe_{m:g}x": sharpe for m, sharpe in costed.items()},
                "seconds": round(seconds, 1),
            }
        )
        run.finish()
    except BaseException:
        run.finish("failed")
        raise

    verdict, adjusted = _verdict(config.mode, p_value, k)
    return ExperimentResult(
        config=config,
        run_id=run.run_id,
        factor_params=params,
        n_shuffles=n,
        n_dropped=int(n_dropped),
        n_symbols=ds.n_symbols,
        n_rebalance_dates=n_rebalances,
        p_value=p_value,
        sharpe_gross=sharpe_gross,
        sharpe_costed=costed,
        null_sharpes=null_sharpes,
        k=k,
        min_shuffles=needed,
        adjusted_p=adjusted,
        verdict=verdict,
        git_commit=commit,
        git_dirty=dirty,
        workers=workers,
        seconds=seconds,
        warnings=warnings,
    )


def format_report(result: ExperimentResult) -> str:
    """The text printed at the end of a run."""
    c = result.config
    if result.git_commit is None:
        code = "commit unknown"
    else:
        code = f"commit {result.git_commit[:7]} ({'DIRTY tree' if result.git_dirty else 'clean tree'})"
    costs = " | ".join(f"{m:g}x {s:.2f}" for m, s in result.sharpe_costed.items())
    lines = [
        f"Experiment   {c.name}  (run {result.run_id})",
        f"Hypothesis   {c.hypothesis}",
        f"Factor       {c.factor} {result.factor_params}",
        f"Window       {c.start} .. {c.end} [{c.period}], {result.n_symbols} symbols, "
        f"{result.n_rebalance_dates} rebalance dates",
        f"Mode         {c.mode}: {result.n_shuffles} shuffles ({result.n_dropped} dropped as NaN), "
        f"{result.workers} worker(s), {result.seconds:.1f}s",
        f"Code         {code}",
        "",
        f"Gross Sharpe       {result.sharpe_gross:.3f}   (no costs; this is what the p-value tests)",
        f"Sharpe at costs    {costs}",
        f"Raw p-value        {result.p_value:.4f}   (gross vs {result.n_shuffles} gross shuffles, one-sided)",
    ]
    if result.k is not None:
        lines.append(f"Hypotheses (k)     {result.k}   (distinct hypotheses in the ledger, this one included)")
    if result.adjusted_p is not None:
        lines.append(f"Adjusted p-value   {result.adjusted_p:.4f}   (Bonferroni: raw p x k, capped at 1)")
    lines.append("")
    lines.extend(f"WARNING: {w}" for w in result.warnings)
    if c.mode != "full":
        lines.append(
            f"{SCREEN_ONLY}. A quick run only shows whether an idea is worth a full run; "
            "it is never evidence that the factor works."
        )
    elif result.k is None:
        lines.append(f"{NO_VERDICT}: the multiple-testing count is not available (see the warning above).")
    else:
        lines.append(
            f"Verdict: {result.verdict}   (adjusted p below {PASS_BELOW} passes, "
            f"above {FAIL_ABOVE} fails, in between is inconclusive)"
        )
    lines.append(
        "Caveat: survivors-only universe (today's large caps). Beating the shuffles "
        "means the signal beat luck, not that the data was fair."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cache help (the script prints this when real prices are not available)
# ---------------------------------------------------------------------------
def cache_error_message(
    exc: CacheIncompleteError,
    command: str,
    *,
    home: Path | None = None,
    windows: bool | None = None,
) -> str:
    """Explain an incomplete cache: the exact rerun command, and whether the
    2004-2024 cache exists on this machine.

    ``command`` is the command to repeat (for example
    ``python scripts/run_experiment.py experiments/x.toml``). ``home`` and
    ``windows`` default to this machine's and exist so tests can set them.
    """
    home = Path.home() if home is None else home
    windows = (os.name == "nt") if windows is None else windows
    expected = home / ".quantlab" / "cache_2004_2024"
    if windows:
        rerun = f'$env:QUANTLAB_CACHE_DIR = "$HOME\\.quantlab\\cache_2004_2024"; {command}'
        shown = "$HOME\\.quantlab\\cache_2004_2024"
    else:
        rerun = f"QUANTLAB_CACHE_DIR=~/.quantlab/cache_2004_2024 {command}"
        shown = "~/.quantlab/cache_2004_2024"
    lines = [f"{exc}.", "This runner never downloads prices."]
    if Path(str(exc.cache_dir)).expanduser().resolve() == expected.resolve():
        lines.append(
            f"{shown} is the cache in use and it is incomplete. It has to be rebuilt "
            "over the full window (PROJECT_HANDOFF.md, Environment) before any run."
        )
    elif expected.is_dir():
        lines += [f"{shown} EXISTS on this machine. Rerun with:", f"    {rerun}"]
    else:
        lines += [
            f"{shown} does NOT exist on this machine, so the command below will fail "
            "until that cache is built or copied here (PROJECT_HANDOFF.md, Environment):",
            f"    {rerun}",
        ]
    return "\n".join(lines)
