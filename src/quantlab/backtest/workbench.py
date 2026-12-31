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
- **A full run's shuffle count is fixed before it starts.** It comes from
  ``shuffles_for_full_run(k)``, where k counts this run too, and nothing
  after that point can change it. Adding shuffles because a result looks
  close would be a way of trying again until it passes.
- **One main delisting assumption.** When the data has delisted stocks with
  an unknown outcome, the config must name the one ``delisting_return`` the
  verdict is about. It is part of the hypothesis, so changing it later is a
  new one. ``delisting_side_checks`` lists other values in advance: they are
  logged with the run, can never pass, and do not raise k. A return the data
  knows is never replaced by either.
- **No downloads.** The dataset is passed in (tests pass the synthetic
  market); the script loads real prices from the local cache only.

Seeds: a full run uses the same seed recipe as ``run_permutations.py``, and
shuffle ``i`` always uses child seed ``i``. So the first 2,000 shuffles of a
full run of a shipped (factor, period) are the shipped 2,000; the p-value
differs slightly when the run is longer. A quick run uses a separate seed
stream, so a later full run of the same config is checked against shuffles
the screen never saw.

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
from quantlab.backtest.delisting import DelistedStock, Delisting
from quantlab.backtest.permutation import (
    COST_MULTIPLIERS,
    DEFAULT_BASE_SEED,
    PERIODS,
    config_entropy,
    null_distribution,
    rebalance_dates,
)
from quantlab.backtest.pipeline import (
    PRICE_FACTOR_BUILDERS,
    drop_dead_scores,
    normalization,
    run_ls_backtest,
)
from quantlab.data.dataset import MarketDataset
from quantlab.exceptions import BacktestError, CacheIncompleteError, ConfigError
from quantlab.research.experiments import ExperimentTracker
from quantlab.research.factors.base import Factor
from quantlab.research.factors.registry import build_factor

__all__ = [
    "FAIL_ABOVE",
    "LEDGER_COLUMNS",
    "LEDGER_SUBDIR",
    "MODES",
    "PASS_BELOW",
    "QUICK_SHUFFLES",
    "SCREEN_ONLY",
    "SIDE_CHECK_ONLY",
    "TOO_FEW_SHUFFLES",
    "ExperimentConfig",
    "ExperimentResult",
    "SideCheck",
    "cache_error_message",
    "count_ledger_hypotheses",
    "format_ledger",
    "format_report",
    "git_state",
    "import_permutation_results",
    "ledger_frame",
    "ledger_verdicts",
    "load_config",
    "parse_config",
    "run_experiment",
]

# Quick is a screen with a fixed count. Full has no constant here: its count
# grows with k and comes from significance.shuffles_for_full_run.
MODES = ("quick", "full")
QUICK_SHUFFLES = 200

# Shuffles per config in the run_permutations.py results shipped with the app.
# An imported result with at least this many is labelled "full".
SHIPPED_SHUFFLES = 2000

# Verdict bands on the Bonferroni-adjusted p-value. Same numbers as
# app/api.py (the package cannot import the app; a test keeps them equal).
PASS_BELOW = 0.05
FAIL_ABOVE = 0.20

SCREEN_ONLY = "SCREEN ONLY, cannot confirm"
SIDE_CHECK_ONLY = "SIDE CHECK, cannot confirm"
TOO_FEW_SHUFFLES = "too few shuffles"

# The ledger lives inside the repo (and is committed) so the count of
# hypotheses tried follows the code between machines.
LEDGER_SUBDIR = Path("results") / "experiments"

UNRECORDED_HYPOTHESIS = "(not recorded: run before the ledger existed)"

CONFIG_FIELDS = (
    "name",
    "factor",
    "period",
    "start",
    "end",
    "mode",
    "hypothesis",
    "delisting_return",
    "delisting_side_checks",
)

LEDGER_COLUMNS = [
    "date",
    "name",
    "factor",
    "factor_params",
    "period",
    "start",
    "end",
    "delisting_return",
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

    ``delisting_return`` is the main assumption for stocks whose delisting
    outcome is unknown (None if the config gives none; there is no default
    value). ``delisting_side_checks`` are the other values to log beside it.
    """

    name: str
    factor: str
    start: str
    end: str
    period: str
    mode: str
    hypothesis: str
    delisting_return: float | None = None
    delisting_side_checks: tuple[float, ...] = ()


def _delisting_number(value: Any, key: str) -> float:
    """A delisting return from the config: a finite number, at least -1.0."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"config field {key!r} takes numbers such as -0.3, got {value!r}")
    if not math.isfinite(value) or value < -1.0:
        raise ConfigError(
            f"config field {key!r}: a delisting return must be finite and at least -1.0 "
            f"(worthless), got {value!r}"
        )
    return float(value) + 0.0  # + 0.0 turns -0.0 into 0.0, so both are logged the same


def _delisting_fields(raw: Mapping[str, Any]) -> tuple[float | None, tuple[float, ...]]:
    """(main assumption, side checks) from the config."""
    main = None
    if "delisting_return" in raw:
        main = _delisting_number(raw["delisting_return"], "delisting_return")
    listed = raw.get("delisting_side_checks", [])
    if not isinstance(listed, list | tuple):
        raise ConfigError("config field 'delisting_side_checks' must be a list, e.g. [-1.0, 0.0]")
    side = tuple(_delisting_number(value, "delisting_side_checks") for value in listed)
    if side and main is None:
        raise ConfigError(
            "'delisting_side_checks' needs a 'delisting_return': name the one main assumption"
        )
    if len({main, *side}) != len(side) + 1:
        raise ConfigError(
            "'delisting_side_checks' must not repeat a value or contain the main 'delisting_return'"
        )
    return main, side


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
    if mode not in MODES:
        raise ConfigError(f"config field 'mode' must be one of {list(MODES)}, got {mode!r}")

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
    delisting_return, side_checks = _delisting_fields(raw)

    return ExperimentConfig(
        name=name,
        factor=factor,
        start=start,
        end=end,
        period=period,
        mode=mode,
        hypothesis=hypothesis.strip(),
        delisting_return=delisting_return,
        delisting_side_checks=side_checks,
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


def count_ledger_hypotheses(runs: pd.DataFrame) -> int:
    """``count_hypotheses(runs)``, checked to be a non-negative integer."""
    k = significance.count_hypotheses(runs)
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
        raise BacktestError(f"count_hypotheses must return a non-negative integer, got {k!r}")
    return int(k)


def _positive_int(value: Any, source: str) -> int:
    """``value`` as an int, or a BacktestError naming the function it came from."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise BacktestError(f"{source} must return a positive integer, got {value!r}")
    return int(value)


def _band(adjusted_p: float) -> str:
    """PASS, FAIL or INCONCLUSIVE for a Bonferroni-adjusted p-value."""
    if adjusted_p < PASS_BELOW:
        return "PASS"
    if adjusted_p > FAIL_ABOVE:
        return "FAIL"
    return "INCONCLUSIVE"


def ledger_verdicts(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """Adjusted p and verdict of every ledger row at the given k.

    Returns columns ``adjusted_p`` and ``verdict`` on ``frame``'s index. Pass
    today's k: both change whenever a new hypothesis is logged, which is why
    they are worked out here and never written to the ledger.

    - a quick run is ``"screen"`` with no adjusted p: it cannot confirm;
    - a run with fewer shuffles than ``min_shuffles_to_pass(k)`` is
      ``"too few shuffles"``. It could not have passed at this k however good
      the factor is, so calling it a FAIL would blame the factor for the test;
    - a run without a p-value (failed or unfinished) is ``"-"``.
    """
    adjusted: list[float] = []
    verdicts: list[str] = []
    for mode, n, p in zip(frame["mode"], frame["n_shuffles"], frame["p_value"], strict=True):
        if pd.isna(p):
            adjusted.append(math.nan)
            verdicts.append("-")
        elif mode == "quick":
            adjusted.append(math.nan)
            verdicts.append("screen")
        else:
            adjusted_p = significance.bonferroni_adjust(float(p), k)
            needed = _positive_int(
                significance.min_shuffles_to_pass(k, PASS_BELOW), "min_shuffles_to_pass"
            )
            adjusted.append(adjusted_p)
            verdicts.append(TOO_FEW_SHUFFLES if n < needed else _band(adjusted_p))
    return pd.DataFrame(
        {"adjusted_p": pd.Series(adjusted, dtype=float), "verdict": pd.Series(verdicts, dtype=object)}
    ).set_index(frame.index)


def _imported_mode(n: int) -> str:
    """Ledger label for a run_permutations.py result with ``n`` shuffles."""
    if n >= SHIPPED_SHUFFLES:
        return "full"
    return "quick" if n == QUICK_SHUFFLES else "custom"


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
                "mode": _imported_mode(n),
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


def format_ledger(frame: pd.DataFrame, *, k: int, show_hypothesis: bool = False) -> str:
    """The ledger as a plain-text table (input: :func:`ledger_frame`).

    ``k`` is today's hypothesis count; the ``adj_p`` and ``verdict`` columns
    are computed from it on the spot (:func:`ledger_verdicts`).
    """
    if frame.empty:
        return "ledger is empty"
    judged = ledger_verdicts(frame, k)
    table = pd.DataFrame(
        {
            "date": [str(d)[:10] for d in frame["date"]],
            "name": frame["name"].astype(str),
            "factor": frame["factor"].astype(str),
            "period": frame["period"].astype(str),
            "delisting_return": [_cell(v, "g") for v in frame["delisting_return"]],
            "mode": frame["mode"].astype(str),
            "n": [_cell(v, ".0f") for v in frame["n_shuffles"]],
            "p": [_cell(v, ".4f") for v in frame["p_value"]],
            "adj_p": [_cell(v, ".4f") for v in judged["adjusted_p"]],
            "verdict": judged["verdict"].astype(str),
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
class SideCheck:
    """The same experiment under another delisting assumption. Never a verdict."""

    delisting_return: float
    sharpe_gross: float
    p_value: float
    n_shuffles: int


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
    k: int
    min_shuffles: int
    adjusted_p: float | None
    verdict: str
    git_commit: str | None
    git_dirty: bool | None
    workers: int
    seconds: float
    warnings: list[str] = field(default_factory=list)
    n_delisted: int = 0
    n_delisted_unknown: int = 0
    side_checks: list[SideCheck] = field(default_factory=list)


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


def _delisted_in_window(
    delistings: Mapping[str, DelistedStock], dataset: MarketDataset, ds: MarketDataset
) -> dict[str, DelistedStock]:
    """The delisted stocks whose last trade is inside the window ``ds``.

    The others cannot be settled in this window: they were gone before it
    started or are still trading when it ends. Entries that contradict the
    prices raise here, before anything is logged.
    """
    inside = {}
    for symbol, stock in delistings.items():
        if symbol not in dataset.close.columns:
            raise ConfigError(f"delistings names a symbol outside the dataset: {symbol}")
        priced = (dataset.open[symbol] > 0) | (dataset.close[symbol] > 0)  # NaN > 0 is False
        later = priced.index[priced & (priced.index > stock.last_trade_date)]
        if len(later):
            raise ConfigError(
                f"{symbol} is delisted after {stock.last_trade_date.date()} but still has "
                f"prices up to {later[-1].date()}"
            )
        if ds.index[0] <= stock.last_trade_date.normalize() <= ds.index[-1]:
            inside[symbol] = stock
    return inside


def _check_delisting_assumption(config: ExperimentConfig, n_unknown: int) -> None:
    """Refuse a missing assumption, a pointless one, or one k would not count."""
    if n_unknown and config.delisting_return is None:
        raise ConfigError(
            f"refusing to run: {n_unknown} stock(s) stop trading in this window with an unknown "
            "outcome. Name the one main assumption in the config, e.g. delisting_return = -0.3. "
            "There is no default"
        )
    if config.delisting_return is None:
        return
    if not n_unknown:
        raise ConfigError(
            "refusing to run: the config has a delisting_return, but no stock stops trading in "
            "this window with an unknown outcome, so it would change nothing. Remove it"
        )
    if not _count_sees_delisting_return():
        raise ConfigError(
            "refusing to run with a delisting_return: count_hypotheses does not count a different "
            "delisting_return as a different hypothesis yet, so k would be too low. "
            "WORKBENCH_TODO.md part G"
        )


def _count_sees_delisting_return() -> bool:
    """Does count_hypotheses tell delisting assumptions apart?

    Asked by trying it on five rows that differ only in delisting_return:
    two blank, two at -0.3 and one at -1.0 are three hypotheses. It does
    since workbench-cp4 (WORKBENCH_TODO.md, part G), so the refusal above no
    longer triggers. The check stays as a safeguard: if a later change broke
    this, k would be too low without anyone noticing.
    """
    row = dict.fromkeys(LEDGER_COLUMNS, "same")
    returns = [math.nan, math.nan, -0.3, -0.3, -1.0]
    probe = pd.DataFrame([{**row, "delisting_return": r} for r in returns], columns=LEDGER_COLUMNS)
    return count_ledger_hypotheses(probe) == 3


def _engine_delistings(
    stocks: Mapping[str, DelistedStock], assumed_return: float | None
) -> dict[str, Delisting] | None:
    """What the engine gets: known returns as they are, unknown ones as assumed."""
    return {s: stock.settled_at(assumed_return) for s, stock in stocks.items()} or None


def _hypothesis_count(ledger: pd.DataFrame, candidate: Mapping[str, Any]) -> int:
    """k: distinct hypotheses in the ledger with the run about to start included."""
    runs = pd.DataFrame([*ledger.to_dict("records"), candidate], columns=LEDGER_COLUMNS)
    k = count_ledger_hypotheses(runs)
    if k < 1:
        raise BacktestError(f"count_hypotheses returned {k} for a ledger that includes this run")
    return k


def _planned_shuffles(mode: str, k: int, needed: int) -> int:
    """How many shuffles this run will do. Decided once, before any of them runs.

    A full run is stopped if ``shuffles_for_full_run`` asks for fewer than
    ``needed``, because such a run could never pass. It is refused
    (ConfigError) if that function raises NotImplementedError.
    """
    if mode != "full":
        return QUICK_SHUFFLES
    try:
        n = _positive_int(significance.shuffles_for_full_run(k), "shuffles_for_full_run")
    except NotImplementedError as exc:
        raise ConfigError(f"refusing to start a full run: {exc}") from exc
    if n < needed:
        raise BacktestError(
            f"shuffles_for_full_run({k}) returned {n}, but at least {needed} shuffles are "
            f"needed for any result to pass at k={k}"
        )
    return n


def _earlier_full_runs(ledger: pd.DataFrame, candidate: Mapping[str, Any]) -> pd.DataFrame:
    """Completed full runs in the ledger that test the candidate's hypothesis.

    "Same hypothesis" is decided by ``count_hypotheses`` itself (a pair that
    counts as one is the same), so the definition lives in one place.
    """
    full = ledger[ledger["mode"] == "full"]
    same = [
        count_ledger_hypotheses(pd.DataFrame([row, candidate], columns=LEDGER_COLUMNS)) == 1
        for row in full.to_dict("records")
    ]
    return full[np.array(same, dtype=bool)]


def run_experiment(
    config: ExperimentConfig,
    dataset: MarketDataset,
    tracker: ExperimentTracker,
    *,
    delistings: Mapping[str, DelistedStock] | None = None,
    workers: int = 1,
    base_seed: int = DEFAULT_BASE_SEED,
    repo_dir: Path | str | None = None,
    echo: Callable[[str], None] | None = None,
) -> ExperimentResult:
    """Run one experiment on ``dataset`` and log it through ``tracker``.

    A quick run does ``QUICK_SHUFFLES`` shuffles. A full run does
    ``shuffles_for_full_run(k)``, with k counting this run; the number is
    fixed, printed and logged before the first backtest.

    ``dataset`` is the full price history (warm-up included); the factor is
    computed on all of it and then trimmed to the config's window, so a date
    gets the same score whatever window is tested.

    ``delistings`` says which stocks stop trading: symbol to
    :class:`DelistedStock` (last trade date, and the return if it is known).
    Unknown returns use ``config.delisting_return``, which is required when a
    stock with an unknown outcome stops trading inside the window and refused
    when none does. The real backtests and their shuffles get the same
    delistings. Each side check is a gross backtest and ``QUICK_SHUFFLES``
    shuffles under its own assumption, using the first shuffles of the main
    run, so the assumption is the only thing that differs.

    ``workers`` spreads the
    shuffles over processes without changing any number. ``repo_dir`` is the
    git checkout whose commit and dirty flag are logged. ``echo`` receives
    progress lines before the long part starts (the script passes ``print``).

    Config problems (unknown factor, window outside the data, not enough
    warm-up, a full run whose shuffle count cannot be worked out) raise
    before anything is logged. Once the backtests start the
    run is in the ledger, and is marked "failed" if they do not finish.
    """
    say = echo if echo is not None else (lambda _line: None)
    t0 = time.perf_counter()
    factor = build_factor(config.factor)
    params = _factor_params_text(factor)
    ds = _window(dataset, config, factor)
    delisted = _delisted_in_window(delistings or {}, dataset, ds)
    n_unknown = sum(stock.known_return is None for stock in delisted.values())
    _check_delisting_assumption(config, n_unknown)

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
        "hypothesis": config.hypothesis,
        "base_seed": base_seed,
        "git_commit": commit,
        "git_dirty": dirty,
        "n_symbols": ds.n_symbols,
        "source": "workbench",
    }
    # Logged only when they apply, so a run without delistings is logged as before.
    if delistings:
        run_config["n_delisted"] = len(delisted)
        run_config["n_delisted_unknown"] = n_unknown
    if config.delisting_return is not None:
        run_config["delisting_return"] = config.delisting_return
    if config.delisting_side_checks:
        run_config["delisting_side_checks"] = list(config.delisting_side_checks)
        run_config["delisting_side_checks_label"] = SIDE_CHECK_ONLY
    ledger = ledger_frame(tracker)
    k = _hypothesis_count(ledger, run_config)
    needed = _positive_int(significance.min_shuffles_to_pass(k, PASS_BELOW), "min_shuffles_to_pass")
    n = _planned_shuffles(config.mode, k, needed)
    run_config["n_shuffles"] = n
    if n < needed:  # only a quick run can get here
        warnings.append(
            f"{n} shuffles can never reach significance at k={k}: the best possible "
            f"adjusted p is {k}/{n + 1} = {k / (n + 1):.4f}; at least {needed} shuffles are needed"
        )
    if config.mode == "full":
        for earlier in _earlier_full_runs(ledger, run_config).to_dict("records"):
            warnings.append(
                f"a full run of this hypothesis is already logged: {earlier['name']}, "
                f"{str(earlier['date'])[:10]}, {earlier['n_shuffles']:.0f} shuffles, raw p "
                f"{earlier['p_value']:.4f} (run {earlier['run_id']}). Running it again does not "
                "raise k, so do not run it again just to get a better p-value"
            )

    # Factor on the full history, then trimmed (same as run_permutations.py).
    raw_scores = drop_dead_scores(factor.compute(dataset), dataset.close)
    zscores = normalization().transform(raw_scores).loc[ds.index]
    n_rebalances = len(rebalance_dates(zscores))
    if n_rebalances == 0:
        raise ConfigError(
            f"factor {config.factor!r} has fewer than 3 valid scores on every day of "
            f"{config.start}..{config.end}, so there is nothing to trade"
        )

    # A quick run draws from its own seed stream (see the module docstring).
    seed_label = config.period if config.mode == "full" else f"{config.period}|{config.mode}"
    entropy = config_entropy(base_seed, config.factor, seed_label)

    say(
        f"{config.name}: {config.factor} {config.start}..{config.end}, {config.mode} "
        f"({n} shuffles at k={k}, fixed now; {workers} worker(s))"
    )
    if config.delisting_return is not None:
        say(f"main delisting assumption: {config.delisting_return:g} (fixed now)")
    for value in config.delisting_side_checks:
        say(f"{SIDE_CHECK_ONLY}: delisting return {value:g}")
    for warning in warnings:
        say(f"WARNING: {warning}")
    main_delistings = _engine_delistings(delisted, config.delisting_return)
    run = tracker.start_run(config.name, run_config)
    try:
        gross = run_ls_backtest(zscores, ds, frictionless=True, delistings=main_delistings)
        sharpe_gross = float(gross.summary()["sharpe"])
        costed = {
            m: float(
                run_ls_backtest(zscores, ds, cost_multiplier=m, delistings=main_delistings)
                .summary()["sharpe"]
            )
            for m in COST_MULTIPLIERS
        }
        # Before the long part: a side check that crashes should not cost a full run.
        side_checks = [
            _side_check(value, delisted, zscores, ds, entropy, workers)
            for value in config.delisting_side_checks
        ]
        null_sharpes, _ = null_distribution(
            zscores, ds, entropy, n, workers=workers, delistings=main_delistings
        )
        p_value, n_dropped = significance.permutation_pvalue(sharpe_gross, null_sharpes)
        p_value = float(p_value)
        seconds = time.perf_counter() - t0
        delisting_metrics: dict[str, float] = {}
        if main_delistings:
            held = int(gross.metadata["n_held_delisted_at_end"])
            delisting_metrics["n_held_delisted_at_end"] = held
            if held:
                warnings.append(
                    f"{held} stock(s) held at the end last traded on the final day of the window. "
                    "They are counted at their last price, so what happened to them afterwards "
                    "is not in this result (LIMITATIONS.md)"
                )
        for check in side_checks:
            key = f"side_check[{check.delisting_return!r}]"
            delisting_metrics[f"{key}.sharpe_gross"] = check.sharpe_gross
            delisting_metrics[f"{key}.p_value"] = check.p_value
            delisting_metrics[f"{key}.n_shuffles"] = check.n_shuffles
        run.log_metrics(
            {
                **delisting_metrics,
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

    adjusted: float | None = None
    verdict = SCREEN_ONLY  # a screen never confirms, whatever its p-value
    if config.mode == "full":
        adjusted = significance.bonferroni_adjust(p_value, k)
        verdict = _band(adjusted)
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
        n_delisted=len(delisted),
        n_delisted_unknown=n_unknown,
        side_checks=side_checks,
    )


def _side_check(
    assumed_return: float,
    delisted: Mapping[str, DelistedStock],
    zscores: pd.DataFrame,
    ds: MarketDataset,
    entropy: list[int],
    workers: int,
) -> SideCheck:
    """Gross Sharpe and raw p with unknown delisting returns set to ``assumed_return``."""
    delistings = _engine_delistings(delisted, assumed_return)
    real = run_ls_backtest(zscores, ds, frictionless=True, delistings=delistings)
    sharpe = float(real.summary()["sharpe"])
    null, _ = null_distribution(
        zscores, ds, entropy, QUICK_SHUFFLES, workers=workers, delistings=delistings
    )
    p_value, _ = significance.permutation_pvalue(sharpe, null)
    return SideCheck(assumed_return, sharpe, float(p_value), QUICK_SHUFFLES)


def _delisting_lines(result: ExperimentResult) -> list[str]:
    """The report's line about delisted stocks (none if the window has none)."""
    if not result.n_delisted:
        return []
    known = result.n_delisted - result.n_delisted_unknown
    line = (
        f"Delistings   {result.n_delisted} stock(s) stop trading in the window: "
        f"{known} with a known return, {result.n_delisted_unknown} unknown"
    )
    if result.config.delisting_return is not None:
        line += f", assumed {result.config.delisting_return:g} (the main assumption)"
    return [line]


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
        *_delisting_lines(result),
        "",
        f"Gross Sharpe       {result.sharpe_gross:.3f}   (no costs; this is what the p-value tests)",
        f"Sharpe at costs    {costs}",
        f"Raw p-value        {result.p_value:.4f}   (gross vs {result.n_shuffles} gross shuffles, one-sided)",
    ]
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
    else:
        lines.append(
            f"Verdict: {result.verdict}   (adjusted p below {PASS_BELOW} passes, "
            f"above {FAIL_ABOVE} fails, in between is inconclusive)"
        )
    if result.side_checks:
        lines.append("")
        lines.extend(
            f"{SIDE_CHECK_ONLY}: delisting return {s.delisting_return:g} gives gross Sharpe "
            f"{s.sharpe_gross:.3f}, raw p {s.p_value:.4f} ({s.n_shuffles} shuffles)"
            for s in result.side_checks
        )
        lines.append("")
    universe = (
        "the universe has delisted stocks, but nothing here checks how it was chosen"
        if result.n_delisted
        else "survivors-only universe (today's large caps)"
    )
    lines.append(
        f"Caveat: {universe}. Beating the shuffles "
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
