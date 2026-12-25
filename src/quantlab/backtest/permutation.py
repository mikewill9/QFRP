"""Shared machinery for the permutation (shuffle) significance test.

Used by ``scripts/run_permutations.py`` (the 55-config grid behind the app)
and by the research workbench (``quantlab.backtest.workbench``), so both run
the *same* shuffle code instead of drifting copies.

The test, in one paragraph: keep the strategy exactly the same, but on every
rebalance date randomly reassign the factor's scores among the stocks that
have one, and re-run the backtest. Do that N times. If the real Sharpe is
no better than those shuffled Sharpes, the factor's ranking carried no
information. Real and shuffled backtests are both run with NO costs (gross):
shuffled portfolios trade about twice as much, so charging costs would push
the shuffles down and make any real factor look better than it is.

Lives in ``backtest`` because of the layering rule in docs/architecture.md:
it imports ``backtest.pipeline``/``backtest.strategy``, ``analytics`` and
``data``, and ``analytics`` itself may only depend on core.

Reproducibility: shuffle ``i`` always uses child seed ``i`` of the config's
``SeedSequence``, whatever the worker count and whatever N is. So the first
200 shuffles of an N=2000 run are the same 200 an N=200 run would draw, and
one worker or sixteen give identical numbers.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.analytics.significance import permute_within_date
from quantlab.backtest.delisting import Delisting
from quantlab.backtest.pipeline import (
    DATA_START,
    GROSS,
    LONG_FRAC,
    REBALANCE_EVERY,
    SHORT_FRAC,
    TICKERS,
    run_ls_backtest,
)
from quantlab.backtest.strategy import signal_to_weights
from quantlab.data.cache import CachedSource
from quantlab.data.dataset import MarketDataset
from quantlab.data.sources.yahoo import YahooFinanceSource
from quantlab.data.validation import DataValidator
from quantlab.exceptions import BacktestError, CacheIncompleteError

__all__ = [
    "COST_MULTIPLIERS",
    "DATA_END",
    "DEFAULT_BASE_SEED",
    "PERIODS",
    "check_cache_complete",
    "config_entropy",
    "load_warm_dataset",
    "null_distribution",
    "rebalance_dates",
    "shuffle_zscores",
]

# ---------------------------------------------------------------------------
# Settings shared by every permutation run
# ---------------------------------------------------------------------------
DATA_END = "2024-12-31"
PERIODS: dict[str, tuple[str, str]] = {
    "2005_2024": ("2005-01-01", "2024-12-31"),
    "2005_2009": ("2005-01-01", "2009-12-31"),
    "2010_2014": ("2010-01-01", "2014-12-31"),
    "2015_2019": ("2015-01-01", "2019-12-31"),
    "2020_2024": ("2020-01-01", "2024-12-31"),
}
COST_MULTIPLIERS = (1.0, 2.0, 3.0)
DEFAULT_BASE_SEED = 20260927


# ---------------------------------------------------------------------------
# Data: real prices come from the local cache only, never a download
# ---------------------------------------------------------------------------
def check_cache_complete(
    tickers: Sequence[str] = TICKERS,
    start: str = DATA_START,
    end: str = DATA_END,
    cache_dir: Path | str | None = None,
) -> None:
    """Raise unless every ticker's cached range covers ``start..end``.

    A partial cache would make CachedSource download the gap and stitch it
    onto older prices with a different adjustment basis. ``cache_dir=None``
    uses the configured cache (``QUANTLAB_CACHE_DIR`` or the default).
    """
    source = CachedSource(YahooFinanceSource(), cache_dir)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    short = []
    for sym in tickers:
        covered = source.cached_range(sym)
        if covered is None or covered[0] > start_ts or covered[1] < end_ts:
            short.append(sym)
    if short:
        raise CacheIncompleteError(source.cache_dir, start, end, short)


def load_warm_dataset(cache_dir: Path | str | None = None) -> MarketDataset:
    """The full ``DATA_START..DATA_END`` price history for ``TICKERS``.

    Call :func:`check_cache_complete` first: on a complete cache this reads
    parquet files and downloads nothing.
    """
    ds = CachedSource(YahooFinanceSource(), cache_dir).fetch(TICKERS, DATA_START, DATA_END)
    DataValidator().validate(ds).raise_for_errors()
    return ds


# ---------------------------------------------------------------------------
# The shuffle
# ---------------------------------------------------------------------------
def rebalance_dates(zscores: pd.DataFrame) -> pd.DatetimeIndex:
    """The dates signal_to_weights trades on, read off its own output.

    Deriving the schedule from signal_to_weights (instead of re-coding its
    rule) guarantees the shuffle hits exactly the rows the portfolio uses.
    """
    weights = signal_to_weights(
        zscores,
        long_frac=LONG_FRAC,
        short_frac=SHORT_FRAC,
        gross=GROSS,
        rebalance_every=REBALANCE_EVERY,
    )
    return pd.DatetimeIndex(weights.index[weights.notna().any(axis=1)])


def shuffle_zscores(
    zscores: pd.DataFrame, dates: pd.DatetimeIndex, rng: np.random.Generator
) -> pd.DataFrame:
    """Copy of ``zscores`` with each rebalance date's row permuted across stocks."""
    shuffled = zscores.copy()
    for date in dates:
        shuffled.loc[date] = permute_within_date(zscores.loc[date], rng)
    return shuffled


def config_entropy(base_seed: int, factor: str, period: str) -> list[int]:
    """Seed entropy unique to this config and stable across runs and machines.

    Python's built-in hash() is randomized per process, so a SHA-256 of the
    config name is used instead.
    """
    digest = hashlib.sha256(f"{factor}|{period}".encode()).digest()
    return [base_seed, int.from_bytes(digest[:8], "little")]


# ---------------------------------------------------------------------------
# The null distribution: N shuffled gross backtests, optionally in parallel
# ---------------------------------------------------------------------------
# Filled once per worker process by _init_null_worker, so the score frame and
# the dataset are sent to each worker once instead of once per shuffle.
_NullState = tuple[
    pd.DataFrame, MarketDataset, pd.DatetimeIndex, Mapping[str, Delisting] | None
]
_NULL_STATE: _NullState | None = None


def _init_null_worker(
    zscores: pd.DataFrame,
    ds: MarketDataset,
    dates: pd.DatetimeIndex,
    delistings: Mapping[str, Delisting] | None,
) -> None:
    global _NULL_STATE
    _NULL_STATE = (zscores, ds, dates, delistings)


def _one_shuffle(
    zscores: pd.DataFrame,
    ds: MarketDataset,
    dates: pd.DatetimeIndex,
    delistings: Mapping[str, Delisting] | None,
    seed: np.random.SeedSequence,
) -> tuple[float, float]:
    """One shuffled gross backtest: (Sharpe, annualized turnover)."""
    shuffled = shuffle_zscores(zscores, dates, np.random.default_rng(seed))
    summary = run_ls_backtest(
        shuffled, ds, frictionless=True, delistings=delistings
    ).summary()
    return float(summary["sharpe"]), float(summary["annualized_turnover"])


def _null_chunk(
    chunk: list[tuple[int, np.random.SeedSequence]],
) -> list[tuple[int, float, float]]:
    """Worker entry point: run the shuffles in ``chunk``, tagged by index."""
    if _NULL_STATE is None:  # pragma: no cover - worker started without initializer
        raise BacktestError("null worker has no data; start it with _init_null_worker")
    zscores, ds, dates, delistings = _NULL_STATE
    return [(i, *_one_shuffle(zscores, ds, dates, delistings, seed)) for i, seed in chunk]


def null_distribution(
    zscores: pd.DataFrame,
    ds: MarketDataset,
    entropy: Sequence[int],
    n: int,
    *,
    workers: int = 1,
    delistings: Mapping[str, Delisting] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Gross Sharpe and annualized turnover of ``n`` shuffled backtests.

    ``zscores`` are the real post-normalization scores on ``ds``'s dates.
    Shuffle ``i`` uses child seed ``i`` of ``SeedSequence(entropy)`` and its
    result is stored at position ``i``, so the returned arrays are identical
    for any ``workers`` (1 runs in this process; more spreads the shuffles
    over that many worker processes). Pass the same ``delistings`` as the
    real backtest got, or the two are not comparable.
    """
    if n < 1:
        raise BacktestError(f"n must be >= 1, got {n}")
    if workers < 1:
        raise BacktestError(f"workers must be >= 1, got {workers}")
    dates = rebalance_dates(zscores)
    seeds = np.random.SeedSequence(list(entropy)).spawn(n)
    sharpes = np.full(n, np.nan)
    turnover = np.full(n, np.nan)
    workers = min(workers, n)

    if workers == 1:
        for i, seed in enumerate(seeds):
            sharpes[i], turnover[i] = _one_shuffle(zscores, ds, dates, delistings, seed)
        return sharpes, turnover

    # Several small chunks per worker keeps the load even when some shuffles
    # finish faster than others. Chunking only groups the work; each result
    # carries its shuffle index, so the grouping cannot change any number.
    size = max(1, math.ceil(n / (workers * 4)))
    indexed = list(enumerate(seeds))
    chunks = [indexed[lo : lo + size] for lo in range(0, n, size)]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_null_worker,
        initargs=(zscores, ds, dates, delistings),
    ) as pool:
        for results in pool.map(_null_chunk, chunks):
            for i, sharpe, turn in results:
                sharpes[i], turnover[i] = sharpe, turn
    return sharpes, turnover
