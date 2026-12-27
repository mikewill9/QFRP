"""The shared shuffle code and the proof that moving it changed no number.

``scripts/run_permutations.py`` used to define rebalance_dates,
shuffle_zscores, config_entropy and the cache check itself. They now live
in ``quantlab.backtest.permutation``. The GOLDEN values below were printed
by the script as it stood BEFORE the move (commit 6dd5c1d), run on the
synthetic market, so a passing test means the refactored script still
produces the same numbers.

The synthetic test compares with a tight tolerance rather than ``==``
because a different numpy/BLAS build may differ in the last bits; the
worker-count tests use exact equality because both sides run on the same
machine through the same code.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from quantlab.backtest.permutation import (
    PERIODS,
    check_cache_complete,
    config_entropy,
    load_warm_dataset,
    null_distribution,
    rebalance_dates,
    shuffle_zscores,
)
from quantlab.backtest.pipeline import PRICE_FACTOR_BUILDERS, normalization
from quantlab.exceptions import BacktestError, CacheIncompleteError

_REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "_test_run_permutations_golden", _REPO / "scripts" / "run_permutations.py"
)
assert _spec is not None and _spec.loader is not None
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

SYNTHETIC_PERIOD = ("2021-01-01", "2021-12-31")
BASE_SEED = 20260927
N = 8

# Output of the pre-refactor run_config(factor, "synthetic_2021", 8, 20260927)
# on the session ``synth`` fixture (12 assets, 2020-2021, seed 42).
GOLDEN = {
    "st_reversal": {
        "p_value": 0.2222222222222222,
        "n_dropped": 0,
        "sharpe_gross": 0.6912251193605926,
        "null_sharpes_gross": [
            0.9089664727827348,
            0.4281652681738851,
            -0.4753111804811589,
            -2.10929893938103,
            -0.3987223812443414,
            -0.13210195037910763,
            -1.6470476236470322,
            0.6867774736145114,
        ],
        "sharpe_1x": 0.6166351887445245,
        "sharpe_2x": 0.5670546183744285,
        "sharpe_3x": 0.5174061629654889,
        "total_return_1x": 0.07330455197066965,
        "max_drawdown_1x": -0.10251523981968136,
        "hit_rate_1x": 0.5440613026819924,
        "turnover_annualized_1x": 11.967103756763379,
        "turnover_annualized_gross": 11.955627412977238,
        "null_turnover_annualized_mean": 11.300648516299109,
        "n_rebalance_dates": 13,
        "seed_entropy": [20260927, 8330676248673317051],
    },
    "price_to_ma": {
        "p_value": 0.4444444444444444,
        "n_dropped": 0,
        "sharpe_gross": 0.1780766236198498,
        "null_sharpes_gross": [
            1.480019372622604,
            -1.0624981934869289,
            -0.48614151767677,
            -0.2182352375581185,
            0.1655381926477327,
            1.5013079421064286,
            -1.4112685479419702,
            1.0115642726771101,
        ],
        "sharpe_1x": 0.10288204991390322,
        "sharpe_2x": 0.05391612137314045,
        "sharpe_3x": 0.0049471454965891734,
        "total_return_1x": 0.005186216745109329,
        "max_drawdown_1x": -0.13759913056365658,
        "hit_rate_1x": 0.49808429118773945,
        "turnover_annualized_1x": 12.139593609326731,
        "turnover_annualized_gross": 12.128971587774458,
        "null_turnover_annualized_mean": 11.59556455138968,
        "n_rebalance_dates": 13,
        "seed_entropy": [20260927, 13246855121207816739],
    },
}


@pytest.fixture
def synthetic_runner(synth, monkeypatch):
    """The script module wired to the synthetic market instead of real prices."""
    monkeypatch.setattr(runner, "_WARM", synth)
    monkeypatch.setattr(runner, "PERIODS", {**runner.PERIODS, "synthetic_2021": SYNTHETIC_PERIOD})
    return runner


def _zscores(synth, factor: str = "st_reversal"):
    ds = synth.between(*SYNTHETIC_PERIOD)
    full = normalization().transform(PRICE_FACTOR_BUILDERS[factor]().compute(synth))
    return full.loc[ds.index], ds


def _assert_matches_golden(record: dict, golden: dict) -> None:
    for key, expected in golden.items():
        if key in ("n_dropped", "n_rebalance_dates", "seed_entropy"):
            assert record[key] == expected, key
        else:
            assert record[key] == pytest.approx(expected, rel=1e-9, abs=1e-12), key


# ------------------------------------------------- regression: same numbers
@pytest.mark.parametrize("factor", sorted(GOLDEN))
def test_run_config_reproduces_pre_refactor_numbers(synthetic_runner, tmp_path, factor):
    path, _ = synthetic_runner.run_config(factor, "synthetic_2021", N, BASE_SEED, tmp_path)
    _assert_matches_golden(json.loads(Path(path).read_text()), GOLDEN[factor])


def test_run_config_same_numbers_with_parallel_shuffles(synthetic_runner, tmp_path):
    path, _ = synthetic_runner.run_config(
        "st_reversal", "synthetic_2021", N, BASE_SEED, tmp_path, shuffle_workers=2
    )
    _assert_matches_golden(json.loads(Path(path).read_text()), GOLDEN["st_reversal"])


def test_run_config_drops_dead_scores_before_normalizing(synthetic_runner, synth, tmp_path, monkeypatch):
    """The hook for WORKBENCH_TODO.md part F: raw scores and closes, full history."""
    seen = []

    def spy(scores, close):
        seen.append((scores, close))
        return scores

    monkeypatch.setattr(synthetic_runner, "drop_dead_scores", spy)
    synthetic_runner.run_config("st_reversal", "synthetic_2021", 1, BASE_SEED, tmp_path)
    ((scores, close),) = seen
    assert scores.equals(PRICE_FACTOR_BUILDERS["st_reversal"]().compute(synth))
    assert close.equals(synth.close)


def test_script_still_exposes_the_names_the_app_and_tests_read():
    # app/api.py reads PERIODS off the script module.
    assert runner.PERIODS is PERIODS
    assert list(runner.PERIODS) == ["2005_2024", "2005_2009", "2010_2014", "2015_2019", "2020_2024"]
    assert runner.DEFAULT_BASE_SEED == 20260927


@pytest.mark.slow
def test_real_cache_reproduces_shipped_result():
    """With the real 2004-2024 cache present, match a shipped JSON exactly.

    Shuffle i uses child seed i for any N, so the first 20 shuffles of this
    run must equal the first 20 of the shipped 2,000. Skipped on machines
    without the cache (it is machine-local and not in git).
    """
    cache = Path.home() / ".quantlab" / "cache_2004_2024"
    try:
        check_cache_complete(cache_dir=cache)
    except CacheIncompleteError:
        pytest.skip(f"no complete real price cache at {cache}")
    shipped = json.loads((_REPO / "results" / "permutations" / "st_reversal_2020_2024.json").read_text())
    n = 20
    warm = load_warm_dataset(cache_dir=cache)
    ds = warm.between(*PERIODS["2020_2024"])
    full = normalization().transform(PRICE_FACTOR_BUILDERS["st_reversal"]().compute(warm))
    sharpes, _ = null_distribution(
        full.loc[ds.index], ds, config_entropy(shipped["base_seed"], "st_reversal", "2020_2024"), n
    )
    assert sharpes == pytest.approx(shipped["null_sharpes_gross"][:n], rel=1e-9, abs=1e-12)


# ------------------------------------------------- parallel == serial
def test_null_distribution_identical_for_one_and_two_workers(synth):
    zscores, ds = _zscores(synth)
    entropy = config_entropy(BASE_SEED, "st_reversal", "synthetic_2021")
    serial = null_distribution(zscores, ds, entropy, N, workers=1)
    parallel = null_distribution(zscores, ds, entropy, N, workers=2)
    assert np.array_equal(serial[0], parallel[0])  # null Sharpes, bit for bit
    assert np.array_equal(serial[1], parallel[1])  # turnover
    assert np.isfinite(serial[0]).all()
    assert len(set(serial[0])) == N  # the shuffles really differ from each other


def test_shuffle_i_does_not_depend_on_how_many_shuffles_are_run(synth):
    zscores, ds = _zscores(synth)
    entropy = config_entropy(BASE_SEED, "st_reversal", "synthetic_2021")
    few, _ = null_distribution(zscores, ds, entropy, 3)
    more, _ = null_distribution(zscores, ds, entropy, 5)
    assert np.array_equal(few, more[:3])


@pytest.mark.parametrize(("n", "workers"), [(0, 1), (4, 0)])
def test_null_distribution_rejects_bad_counts(synth, n, workers):
    zscores, ds = _zscores(synth)
    with pytest.raises(BacktestError):
        null_distribution(zscores, ds, [1, 2], n, workers=workers)


# ------------------------------------------------- the pieces that moved
def test_config_entropy_matches_the_shipped_results():
    shipped = json.loads((_REPO / "results" / "permutations" / "st_reversal_2020_2024.json").read_text())
    assert config_entropy(20260927, "st_reversal", "2020_2024") == shipped["seed_entropy"]
    assert config_entropy(20260927, "st_reversal", "2020_2024") != config_entropy(
        20260927, "st_reversal", "2015_2019"
    )


def test_shuffle_touches_only_rebalance_dates_and_keeps_each_days_values(synth):
    zscores, _ = _zscores(synth)
    dates = rebalance_dates(zscores)
    shuffled = shuffle_zscores(zscores, dates, np.random.default_rng(0))
    others = zscores.index.difference(dates)
    assert len(dates) == 13
    assert shuffled.loc[others].equals(zscores.loc[others])
    assert not shuffled.loc[dates].equals(zscores.loc[dates])
    for date in dates:
        assert sorted(shuffled.loc[date].dropna()) == sorted(zscores.loc[date].dropna())


def test_cache_check_raises_and_names_the_cache(tmp_path):
    with pytest.raises(CacheIncompleteError) as info:
        check_cache_complete(["AAA", "BBB"], cache_dir=tmp_path)
    assert info.value.missing == ["AAA", "BBB"]
    assert info.value.cache_dir == tmp_path
    assert str(tmp_path) in str(info.value)
