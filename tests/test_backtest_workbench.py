"""The research workbench: config, runner, ledger. All on synthetic data.

The hypothesis count and the shuffle counts come from three functions in
analytics/significance.py that Michael wrote. Tests here replace them with
fixed fakes (the ``few_shuffles`` and ``multiple_testing`` fixtures), so
runs stay small. The real functions are tested in
tests/test_significance_workbench.py.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import app.api
import numpy as np
import pandas as pd
import pytest

from quantlab.analytics import significance
from quantlab.analytics.significance import permutation_pvalue
from quantlab.backtest import permutation, workbench
from quantlab.backtest.permutation import (
    DEFAULT_BASE_SEED,
    PERIODS,
    config_entropy,
    null_distribution,
)
from quantlab.backtest.pipeline import PRICE_FACTOR_BUILDERS, normalization, run_ls_backtest
from quantlab.backtest.workbench import (
    LEDGER_COLUMNS,
    SCREEN_ONLY,
    TOO_FEW_SHUFFLES,
    ExperimentConfig,
    cache_error_message,
    format_ledger,
    format_report,
    git_state,
    import_permutation_results,
    ledger_frame,
    ledger_verdicts,
    load_config,
    parse_config,
    run_experiment,
)
from quantlab.exceptions import BacktestError, CacheIncompleteError, ConfigError
from quantlab.research.experiments import ExperimentTracker

_REPO = Path(__file__).resolve().parent.parent
START, END = "2021-01-01", "2021-12-31"
HYPOTHESIS = "Last week's losers bounce back, so short-term reversal beats shuffled scores."


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_{name}", _REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_config(**overrides) -> dict:
    raw = {
        "name": "reversal_test",
        "factor": "st_reversal",
        "start": START,
        "end": END,
        "mode": "quick",
        "hypothesis": HYPOTHESIS,
    }
    raw.update(overrides)
    return {k: v for k, v in raw.items() if v is not None}


def config(**overrides) -> ExperimentConfig:
    return parse_config(raw_config(**overrides))


@pytest.fixture
def tracker(tmp_path) -> ExperimentTracker:
    return ExperimentTracker(tmp_path / "ledger")


@pytest.fixture(autouse=True)
def few_shuffles(monkeypatch):
    """6 shuffles for a quick run and 10 for a full one, so each test takes a moment."""
    monkeypatch.setattr(workbench, "QUICK_SHUFFLES", 6)
    monkeypatch.setattr(significance, "shuffles_for_full_run", lambda k: 10)
    monkeypatch.setattr(significance, "min_shuffles_to_pass", lambda k, alpha=0.05: 1)


@pytest.fixture
def multiple_testing(monkeypatch):
    """Fix the hypothesis count, the minimum to pass and the full-run count."""

    def install(k=1, needed=1, full=10):
        monkeypatch.setattr(significance, "count_hypotheses", lambda runs: k)
        monkeypatch.setattr(significance, "min_shuffles_to_pass", lambda k, alpha=0.05: needed)
        monkeypatch.setattr(significance, "shuffles_for_full_run", lambda k: full)

    return install


@pytest.fixture
def forced_p(monkeypatch):
    """Make the permutation test report a chosen p-value."""

    def install(p):
        monkeypatch.setattr(significance, "permutation_pvalue", lambda real, null: (p, 0))

    return install


# ===================================================================== config
def test_named_period_config():
    cfg = config(start=None, end=None, period="2015_2019", mode="full")
    assert (cfg.start, cfg.end, cfg.period) == (*PERIODS["2015_2019"], "2015_2019")
    assert cfg.hypothesis == HYPOTHESIS


def test_custom_window_config_gets_a_date_label():
    cfg = config(start="2012-01-01", end="2016-12-31")
    assert cfg.period == "2012-01-01_2016-12-31"


def test_dates_matching_a_named_period_get_that_periods_label():
    cfg = config(start="2020-01-01", end="2024-12-31")
    assert cfg.period == "2020_2024"


def test_a_quick_run_is_200_shuffles(monkeypatch):
    monkeypatch.undo()  # drop the few_shuffles override: check the module's own value
    assert workbench.QUICK_SHUFFLES == 200


def test_load_config_reads_toml_including_unquoted_dates(tmp_path):
    path = tmp_path / "exp.toml"
    path.write_text(
        'name = "toml_test"\nfactor = "st_reversal"\nstart = 2021-01-01\n'
        f'end = "2021-12-31"\nmode = "full"\nhypothesis = "{HYPOTHESIS}"\n'
    )
    cfg = load_config(path)
    assert (cfg.name, cfg.start, cfg.end, cfg.mode) == ("toml_test", START, END, "full")


def test_template_config_is_refused_until_filled_in():
    with pytest.raises(ConfigError, match="hypothesis"):
        load_config(_REPO / "experiments" / "TEMPLATE.toml")


@pytest.mark.parametrize("hypothesis", [None, "", "   \n", 42])
def test_missing_or_blank_hypothesis_refuses_to_run(hypothesis):
    raw = raw_config()
    if hypothesis is None:
        del raw["hypothesis"]
    else:
        raw["hypothesis"] = hypothesis
    with pytest.raises(ConfigError, match="refusing to run: 'hypothesis' is required"):
        parse_config(raw)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"period": "2015_2019"}, "either 'period' or both"),  # period AND dates
        ({"start": None, "end": None}, "either 'period' or both"),  # neither
        ({"end": None}, "given together"),
        ({"start": None, "end": None, "period": "1999_2000"}, "unknown period"),
        ({"start": "2021-13-01"}, "YYYY-MM-DD"),
        ({"start": "2022-01-01"}, "must be before"),
        ({"mode": "medium"}, "'mode' must be one of"),
        ({"name": "has space"}, "'name' may contain"),
        ({"name": ""}, "'name' is required"),
        ({"factor": ""}, "'factor' is required"),
        ({"hypotheis": "typo"}, "unknown config field"),
        ({"n_shuffles": 50}, "unknown config field"),
    ],
)
def test_bad_configs_raise(overrides, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw_config(**overrides))


def test_missing_config_file_and_bad_toml_raise(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("name = \n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(bad)


# ============================================================== what is logged
def test_run_logs_every_required_field(synth, tracker):
    result = run_experiment(config(), synth, tracker, repo_dir=_REPO)
    manifest = json.loads((tracker.root / "reversal_test" / result.run_id / "manifest.json").read_text())

    assert manifest["status"] == "completed"
    cfg = manifest["config"]
    assert cfg["name"] == "reversal_test"
    assert cfg["factor"] == "st_reversal"
    assert json.loads(cfg["factor_params"]) == {"lookback": 5, "min_history": 6}
    assert (cfg["start"], cfg["end"], cfg["period"]) == (START, END, f"{START}_{END}")
    assert cfg["mode"] == "quick"
    assert cfg["n_shuffles"] == 6
    assert cfg["hypothesis"] == HYPOTHESIS
    assert cfg["base_seed"] == DEFAULT_BASE_SEED
    assert len(cfg["git_commit"]) == 40  # the repo's commit hash
    assert isinstance(cfg["git_dirty"], bool)
    assert cfg["n_symbols"] == 12
    assert cfg["source"] == "workbench"

    metrics = manifest["metrics"]
    assert set(metrics) == {
        "p_value", "n_dropped", "sharpe_gross", "sharpe_1x", "sharpe_2x", "sharpe_3x", "seconds",
    }  # fmt: skip
    assert metrics["p_value"] == result.p_value
    assert metrics["sharpe_gross"] == result.sharpe_gross
    assert [metrics["sharpe_1x"], metrics["sharpe_2x"], metrics["sharpe_3x"]] == list(
        result.sharpe_costed.values()
    )
    assert metrics["seconds"] >= 0


def test_numbers_match_an_independent_computation(synth, tracker):
    """Full mode: same backtests, same seeds, same p-value as doing it by hand."""
    result = run_experiment(config(mode="full"), synth, tracker)

    ds = synth.between(START, END)
    zscores = normalization().transform(PRICE_FACTOR_BUILDERS["st_reversal"]().compute(synth)).loc[ds.index]
    gross = float(run_ls_backtest(zscores, ds, frictionless=True).summary()["sharpe"])
    entropy = config_entropy(DEFAULT_BASE_SEED, "st_reversal", f"{START}_{END}")
    null, _ = null_distribution(zscores, ds, entropy, 10)
    p, dropped = permutation_pvalue(gross, null)

    assert result.sharpe_gross == gross
    assert np.array_equal(result.null_sharpes, null)
    assert (result.p_value, result.n_dropped) == (p, dropped)
    assert result.sharpe_costed[1.0] == float(run_ls_backtest(zscores, ds).summary()["sharpe"])
    # costs only ever hurt: gross > 1x > 2x > 3x
    assert gross > result.sharpe_costed[1.0] > result.sharpe_costed[2.0] > result.sharpe_costed[3.0]


def test_quick_and_full_draw_different_shuffles(synth, tracker, monkeypatch):
    monkeypatch.setattr(significance, "shuffles_for_full_run", lambda k: 6)
    quick = run_experiment(config(mode="quick"), synth, tracker)
    full = run_experiment(config(mode="full"), synth, tracker)
    assert quick.sharpe_gross == full.sharpe_gross  # same real strategy
    assert not np.array_equal(quick.null_sharpes, full.null_sharpes)


def test_worker_count_does_not_change_the_result(synth, tracker):
    one = run_experiment(config(mode="full"), synth, tracker, workers=1)
    two = run_experiment(config(mode="full"), synth, tracker, workers=2)
    assert np.array_equal(one.null_sharpes, two.null_sharpes)
    assert one.p_value == two.p_value


# ==================================================================== verdicts
def test_quick_run_is_screen_only_and_never_a_pass(synth, tracker, multiple_testing, forced_p):
    multiple_testing(k=1, needed=1)  # nothing stands in the way of a pass ...
    forced_p(0.0001)  # ... and the p-value is as good as it gets
    result = run_experiment(config(mode="quick"), synth, tracker)
    report = format_report(result)
    assert result.verdict == SCREEN_ONLY == "SCREEN ONLY, cannot confirm"
    assert result.adjusted_p is None
    assert "SCREEN ONLY, cannot confirm" in report
    assert "PASS" not in report


def test_full_run_can_pass(synth, tracker, multiple_testing, forced_p):
    multiple_testing(k=1, needed=1)
    forced_p(0.0001)
    result = run_experiment(config(mode="full"), synth, tracker)
    assert result.verdict == "PASS"
    assert "Verdict: PASS" in format_report(result)
    assert "SCREEN ONLY" not in format_report(result)


@pytest.mark.parametrize(
    ("k", "verdict", "adjusted"),
    [(4, "PASS", 0.04), (5, "INCONCLUSIVE", 0.05), (20, "INCONCLUSIVE", 0.20), (21, "FAIL", 0.21), (500, "FAIL", 1.0)],
)
def test_full_verdict_uses_the_bonferroni_adjusted_p(
    synth, tracker, multiple_testing, forced_p, k, verdict, adjusted
):
    multiple_testing(k=k, needed=1)
    forced_p(0.01)
    result = run_experiment(config(mode="full"), synth, tracker)
    assert result.k == k
    assert result.adjusted_p == pytest.approx(adjusted)
    assert result.verdict == verdict


def test_verdict_bands_match_the_app():
    assert workbench.PASS_BELOW == app.api.PASS_BELOW
    assert workbench.FAIL_ABOVE == app.api.FAIL_ABOVE


def test_quick_run_warns_that_its_shuffle_count_can_never_pass(synth, tracker, multiple_testing):
    multiple_testing(k=56, needed=1120)
    lines: list[str] = []
    result = run_experiment(config(mode="quick"), synth, tracker, echo=lines.append)
    warning = "6 shuffles can never reach significance at k=56"
    assert any(warning in w for w in result.warnings)
    assert "at least 1120 shuffles are needed" in format_report(result)
    assert any(line.startswith("WARNING") and warning in line for line in lines)  # said up front


def test_no_such_warning_when_the_shuffle_count_is_enough(synth, tracker, multiple_testing):
    multiple_testing(k=1, needed=10)
    result = run_experiment(config(mode="full"), synth, tracker)
    assert not any("can never reach significance" in w for w in result.warnings)


# ================================================== how many shuffles a full run does
def test_full_run_asks_for_its_count_once_with_this_run_in_k(synth, tracker, monkeypatch):
    asked = []

    def count_for(k):
        asked.append(k)
        return 7 + k

    monkeypatch.setattr(significance, "shuffles_for_full_run", count_for)
    first = run_experiment(config(mode="full"), synth, tracker)
    second = run_experiment(config(mode="full", factor="price_to_ma", name="second"), synth, tracker)
    assert asked == [1, 2]  # an empty ledger is k=1, because this run counts
    assert (first.n_shuffles, second.n_shuffles) == (8, 9)
    assert len(second.null_sharpes) == 9


def test_quick_run_ignores_the_full_run_rule(synth, tracker, monkeypatch):
    def must_not_be_called(k):
        raise AssertionError("a quick run asked for the full-run shuffle count")

    monkeypatch.setattr(significance, "shuffles_for_full_run", must_not_be_called)
    assert run_experiment(config(mode="quick"), synth, tracker).n_shuffles == 6


@pytest.mark.parametrize("p_value", [0.0001, 0.049, 0.06, 0.9])
def test_count_is_logged_before_any_backtest_and_no_result_changes_it(
    synth, tracker, monkeypatch, forced_p, p_value
):
    forced_p(p_value)
    logged_at_first_backtest = []
    counts_run = []
    real_backtest, real_null = workbench.run_ls_backtest, workbench.null_distribution

    def backtest_spy(*args, **kwargs):
        if not logged_at_first_backtest:
            logged_at_first_backtest.append(tracker.runs()["config.n_shuffles"].iloc[0])
        return real_backtest(*args, **kwargs)

    def null_spy(zscores, ds, entropy, n, **kwargs):
        counts_run.append(n)
        return real_null(zscores, ds, entropy, n, **kwargs)

    monkeypatch.setattr(workbench, "run_ls_backtest", backtest_spy)
    monkeypatch.setattr(workbench, "null_distribution", null_spy)
    run_experiment(config(mode="full"), synth, tracker)
    assert logged_at_first_backtest == [10]  # in the ledger before anything was computed
    assert counts_run == [10]  # one batch, whatever the p-value turned out to be
    assert list(ledger_frame(tracker)["n_shuffles"]) == [10]


def test_full_run_refuses_to_start_while_the_rule_is_a_stub(synth, tracker, monkeypatch):
    def stub(k):
        raise NotImplementedError("shuffles_for_full_run is not written yet: WORKBENCH_TODO.md part D")

    monkeypatch.setattr(significance, "shuffles_for_full_run", stub)
    with pytest.raises(ConfigError, match="refusing to start a full run: .*WORKBENCH_TODO.md part D"):
        run_experiment(config(mode="full"), synth, tracker)
    assert tracker.runs().empty  # nothing logged, so k did not move
    assert run_experiment(config(mode="quick"), synth, tracker).verdict == SCREEN_ONLY


@pytest.mark.parametrize("bad", [0, -5, 11200.0, True, None])
def test_nonsense_from_shuffles_for_full_run_raises(synth, tracker, monkeypatch, bad):
    monkeypatch.setattr(significance, "shuffles_for_full_run", lambda k: bad)
    with pytest.raises(BacktestError, match="shuffles_for_full_run must return a positive integer"):
        run_experiment(config(mode="full"), synth, tracker)
    assert tracker.runs().empty


def test_a_full_count_that_could_never_pass_raises(synth, tracker, multiple_testing):
    multiple_testing(k=56, needed=1120, full=1119)
    with pytest.raises(BacktestError, match="at least 1120 shuffles"):
        run_experiment(config(mode="full"), synth, tracker)
    assert tracker.runs().empty


def test_a_longer_full_run_starts_with_the_same_shuffles(synth, tracker, monkeypatch):
    short = run_experiment(config(mode="full"), synth, tracker)
    monkeypatch.setattr(significance, "shuffles_for_full_run", lambda k: 25)
    longer = run_experiment(config(mode="full"), synth, tracker, workers=2)
    assert len(longer.null_sharpes) == 25
    assert np.array_equal(longer.null_sharpes[:10], short.null_sharpes)


def test_first_2000_shuffles_of_an_11200_run_use_the_old_seeds(synth, monkeypatch):
    """The real counts. Each backtest is replaced by one draw from its seed."""

    def draw_only(zscores, ds, dates, delistings, seed):
        return float(np.random.default_rng(seed).random()), 0.0

    monkeypatch.setattr(permutation, "_one_shuffle", draw_only)
    ds = synth.between(START, END)
    zscores = normalization().transform(PRICE_FACTOR_BUILDERS["st_reversal"]().compute(synth)).loc[ds.index]
    entropy = config_entropy(DEFAULT_BASE_SEED, "st_reversal", "2020_2024")
    old, _ = null_distribution(zscores, ds, entropy, 2000)
    new, _ = null_distribution(zscores, ds, entropy, 11_200)
    assert np.array_equal(new[:2000], old)
    assert len(set(new)) == 11_200  # and the extra shuffles are new ones


def test_full_runs_are_labelled_full_whatever_their_count(synth, tracker, multiple_testing):
    multiple_testing(full=13)
    run_experiment(config(mode="full"), synth, tracker)
    row = ledger_frame(tracker).iloc[0]
    assert (row["mode"], row["n_shuffles"]) == ("full", 13)


# ================================================== a full run that was already done
def _already_logged(lines: list[str]) -> list[str]:
    return [line for line in lines if "already logged" in line]


def test_says_so_before_running_when_a_full_run_is_already_logged(synth, tracker, monkeypatch):
    first = run_experiment(config(mode="full", name="first_try"), synth, tracker)
    lines: list[str] = []
    seen_when_shuffling = []
    real_null = workbench.null_distribution

    def null_spy(*args, **kwargs):
        seen_when_shuffling.extend(_already_logged(lines))
        return real_null(*args, **kwargs)

    monkeypatch.setattr(workbench, "null_distribution", null_spy)
    again = run_experiment(config(mode="full", name="second_try"), synth, tracker, echo=lines.append)
    assert len(seen_when_shuffling) == 1  # printed before the first shuffle
    message = seen_when_shuffling[0]
    assert "first_try" in message and first.run_id in message
    assert "10 shuffles" in message and f"raw p {first.p_value:.4f}" in message
    assert again.k == 1  # still one hypothesis


def test_no_such_message_for_other_hypotheses_quick_runs_or_crashes(synth, tracker, monkeypatch):
    lines: list[str] = []

    def run(**overrides):
        return run_experiment(config(**overrides), synth, tracker, echo=lines.append)

    run(mode="quick")  # a screen of the same hypothesis is not a full run
    run(mode="full", factor="price_to_ma")  # another factor
    run(mode="full", end="2021-11-30")  # other dates
    with monkeypatch.context() as patch:
        patch.setattr(workbench, "null_distribution", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            run(mode="full")  # crashed: no result was ever seen
    run(mode="full")
    assert _already_logged(lines) == []
    run(mode="quick")  # a new screen after a full run does not need the message
    assert _already_logged(lines) == []


def test_count_hypotheses_sees_the_ledger_plus_this_run(synth, tracker, monkeypatch):
    seen = []

    def spy(runs):
        seen.append(runs.copy())
        return len(runs)

    monkeypatch.setattr(significance, "count_hypotheses", spy)
    monkeypatch.setattr(significance, "min_shuffles_to_pass", lambda k, alpha=0.05: 1)
    run_experiment(config(mode="quick"), synth, tracker)
    result = run_experiment(config(mode="full", name="second"), synth, tracker)

    assert [len(frame) for frame in seen] == [1, 2]
    assert list(seen[1].columns) == LEDGER_COLUMNS
    assert list(seen[1]["mode"]) == ["quick", "full"]  # the earlier run, then this one
    assert list(seen[1]["factor"]) == ["st_reversal", "st_reversal"]
    assert seen[1]["factor_params"].nunique() == 1
    assert result.k == 2


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3"])
def test_nonsense_from_count_hypotheses_raises(synth, tracker, monkeypatch, bad):
    monkeypatch.setattr(significance, "count_hypotheses", lambda runs: bad)
    with pytest.raises(BacktestError, match="count_hypotheses"):
        run_experiment(config(), synth, tracker)


# ====================================================== refusing bad experiments
def test_unknown_factor_raises_and_logs_nothing(synth, tracker):
    with pytest.raises(ConfigError, match="unknown factor 'not_a_factor'"):
        run_experiment(config(factor="not_a_factor"), synth, tracker)
    assert tracker.runs().empty


def test_window_outside_the_data_raises(synth, tracker):
    with pytest.raises(ConfigError, match="outside the available prices"):
        run_experiment(config(end="2022-06-30"), synth, tracker)
    with pytest.raises(ConfigError, match="outside the available prices"):
        run_experiment(config(start="2019-06-01"), synth, tracker)
    assert tracker.runs().empty


def test_not_enough_warmup_raises(synth, tracker):
    # 12-1 momentum needs 253 bars; mid-2020 has about 110 behind it.
    with pytest.raises(ConfigError, match="needs 253 bars of history"):
        run_experiment(config(factor="momentum", start="2020-06-01"), synth, tracker)
    assert tracker.runs().empty


def test_a_crash_mid_run_is_logged_as_failed(synth, tracker, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("worker died")

    monkeypatch.setattr(workbench, "null_distribution", boom)
    with pytest.raises(RuntimeError, match="worker died"):
        run_experiment(config(), synth, tracker)
    assert list(tracker.runs()["status"]) == ["failed"]
    assert ledger_frame(tracker).empty  # failed runs are not counted ...
    assert len(ledger_frame(tracker, include_unfinished=True)) == 1  # ... but are kept


# ====================================================================== ledger
def test_ledger_frame_has_one_row_per_completed_run(synth, tracker):
    assert list(ledger_frame(tracker).columns) == LEDGER_COLUMNS
    assert ledger_frame(tracker).empty
    first = run_experiment(config(), synth, tracker)
    second = run_experiment(config(mode="full", name="second"), synth, tracker)
    frame = ledger_frame(tracker)
    assert list(frame.columns) == LEDGER_COLUMNS
    assert list(frame["run_id"]) == [first.run_id, second.run_id]  # oldest first
    assert list(frame["name"]) == ["reversal_test", "second"]
    assert list(frame["p_value"]) == [first.p_value, second.p_value]
    assert list(frame["hypothesis"]) == [HYPOTHESIS, HYPOTHESIS]


def test_format_ledger(synth, tracker):
    assert format_ledger(ledger_frame(tracker), k=0) == "ledger is empty"
    result = run_experiment(config(), synth, tracker)
    text = format_ledger(ledger_frame(tracker), k=1)
    header, row = text.splitlines()
    assert header.split() == [
        "date", "name", "factor", "period", "delisting_return", "mode", "n", "p", "adj_p", "verdict", "gross",
        "1x", "2x", "3x", "commit", "dirty", "sec", "status",
    ]  # fmt: skip
    assert "reversal_test" in row and "st_reversal" in row and "completed" in row
    assert f"{result.p_value:.4f}" in row
    assert HYPOTHESIS not in text
    assert HYPOTHESIS in format_ledger(ledger_frame(tracker), k=1, show_hypothesis=True)


# ==================================================== verdicts at today's k
@pytest.fixture
def needs_20_per_hypothesis(monkeypatch):
    """The minimum to pass at alpha = 0.05 is 20 shuffles per hypothesis."""
    monkeypatch.setattr(significance, "min_shuffles_to_pass", lambda k, alpha=0.05: 20 * k)


def _rows(*rows: tuple[str, int, float]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["mode", "n_shuffles", "p_value"]).reindex(columns=LEDGER_COLUMNS)


@pytest.mark.parametrize(
    ("k", "adjusted", "verdict"),
    [
        (1, 0.004, "PASS"),
        (12, 0.048, "PASS"),
        (13, 0.052, "INCONCLUSIVE"),
        (50, 0.200, "INCONCLUSIVE"),
        (51, 0.204, "FAIL"),
        (100, 0.400, "FAIL"),  # 2,000 shuffles are just enough at k = 100 ...
        (101, 0.404, TOO_FEW_SHUFFLES),  # ... and one hypothesis later they are not
    ],
)
def test_the_same_run_is_judged_again_as_k_grows(needs_20_per_hypothesis, k, adjusted, verdict):
    judged = ledger_verdicts(_rows(("full", 2000, 0.004)), k)
    assert judged["adjusted_p"].iloc[0] == pytest.approx(adjusted)
    assert judged["verdict"].iloc[0] == verdict


def test_too_few_shuffles_is_never_called_a_fail(needs_20_per_hypothesis):
    judged = ledger_verdicts(_rows(("full", 2000, 0.99), ("full", 11_200, 0.99)), 200)
    assert list(judged["verdict"]) == [TOO_FEW_SHUFFLES, "FAIL"]


def test_quick_runs_show_screen_and_no_adjusted_p(needs_20_per_hypothesis):
    judged = ledger_verdicts(_rows(("quick", 200, 0.005), ("quick", 200, 0.99)), 1)
    assert list(judged["verdict"]) == ["screen", "screen"]
    assert judged["adjusted_p"].isna().all()


def test_runs_without_a_p_value_have_no_verdict():
    # Only failed runs in the ledger: k is 0, and there is nothing to adjust.
    judged = ledger_verdicts(_rows(("full", 2000, float("nan")), ("quick", 200, float("nan"))), 0)
    assert list(judged["verdict"]) == ["-", "-"]


def test_adjusted_p_and_verdict_are_never_stored(synth, tracker):
    result = run_experiment(config(mode="full"), synth, tracker)
    path = tracker.root / "reversal_test" / result.run_id / "manifest.json"
    before = path.read_text()
    format_ledger(ledger_frame(tracker), k=5)
    assert path.read_text() == before  # printing the table writes nothing
    manifest = json.loads(before)
    stored = set(manifest["config"]) | set(manifest["metrics"])
    assert not {name for name in stored if "adj" in name or "verdict" in name or name == "k"}


def _fake_result(factor: str, period: str, p_value: float) -> dict:
    """The fields of a run_permutations.py JSON that the import reads."""
    start, end = PERIODS[period]
    return {
        "factor": factor,
        "period": period,
        "start": start,
        "end": end,
        "base_seed": 20260927,
        "n_shuffles": 2000,
        "p_value": p_value,
        "n_dropped": 0,
        "sharpe_gross": 0.5,
        "sharpe_1x": 0.4,
        "sharpe_2x": None,  # the runner writes null for a non-finite number
        "sharpe_3x": 0.2,
        "settings": {"n_tickers": 148},
        "provenance": {
            "git_commit": "a" * 40,
            "created_utc": "2026-09-27T19:49:14+00:00",
            "seconds": 1045.4,
        },
    }


def test_import_adds_history_once(tmp_path, tracker):
    results = tmp_path / "results" / "permutations"
    results.mkdir(parents=True)
    for i, (factor, period) in enumerate([("momentum", "2005_2009"), ("st_reversal", "2020_2024")]):
        (results / f"{factor}_{period}.json").write_text(
            json.dumps(_fake_result(factor, period, 0.1 * (i + 1)))
        )
    files = sorted(results.glob("*.json"))

    assert import_permutation_results(tracker, files, repo_dir=tmp_path) == (2, 0)
    assert import_permutation_results(tracker, files, repo_dir=tmp_path) == (0, 2)  # repeat is a no-op

    frame = ledger_frame(tracker)
    assert len(frame) == 2
    row = frame[frame["factor"] == "momentum"].iloc[0]
    assert row["name"] == "momentum_2005_2009"
    assert json.loads(row["factor_params"]) == {"lookback": 252, "skip": 21, "min_history": 253}
    assert (row["start"], row["end"], row["period"]) == ("2005-01-01", "2009-12-31", "2005_2009")
    assert (row["mode"], row["n_shuffles"]) == ("full", 2000)
    assert row["p_value"] == pytest.approx(0.1)
    assert np.isnan(row["sharpe_2x"])
    assert row["git_commit"] == "a" * 40
    assert row["date"] == "2026-09-27T19:49:14+00:00"  # when it was run, not when imported
    assert row["seconds"] == pytest.approx(1045.4)
    assert row["source"] == "import"
    assert row["hypothesis"] == workbench.UNRECORDED_HYPOTHESIS
    assert not isinstance(row["git_dirty"], bool)  # unknown for old runs


@pytest.mark.parametrize(
    ("n", "mode"), [(200, "quick"), (1000, "custom"), (2000, "full"), (11_200, "full"), (20_000, "full")]
)
def test_import_labels_a_long_run_full(tmp_path, tracker, monkeypatch, n, mode):
    monkeypatch.setattr(workbench, "QUICK_SHUFFLES", 200)
    path = tmp_path / "momentum_2005_2009.json"
    path.write_text(json.dumps({**_fake_result("momentum", "2005_2009", 0.1), "n_shuffles": n}))
    import_permutation_results(tracker, [path], repo_dir=tmp_path)
    assert list(ledger_frame(tracker)["mode"]) == [mode]


def test_import_rejects_a_file_outside_the_repo(tmp_path, tracker):
    outside = tmp_path / "elsewhere.json"
    outside.write_text(json.dumps(_fake_result("momentum", "2005_2009", 0.1)))
    with pytest.raises(ConfigError, match="not inside the repository"):
        import_permutation_results(tracker, [outside], repo_dir=tmp_path / "repo")


def test_the_50_shipped_results_import_with_their_own_p_values(tracker):
    files = sorted((_REPO / "results" / "permutations").glob("*.json"))
    assert import_permutation_results(tracker, files, repo_dir=_REPO) == (50, 0)
    frame = ledger_frame(tracker).set_index("name")
    assert len(frame) == 50
    assert set(frame["mode"]) == {"full"} and set(frame["n_shuffles"]) == {2000}
    for path in files:
        shipped = json.loads(path.read_text())
        assert frame.loc[path.stem, "p_value"] == shipped["p_value"]
        assert frame.loc[path.stem, "sharpe_gross"] == shipped["sharpe_gross"]


# ================================================================== provenance
def test_git_state_unknown_outside_a_checkout(tmp_path):
    assert git_state(None) == (None, None)
    assert git_state(tmp_path) == (None, None)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_state_dirty_flag_ignores_the_ledger(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )  # fmt: skip

    git("init")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-m", "first")
    ledger = tmp_path / "results" / "experiments"

    commit, dirty = git_state(tmp_path, exclude=ledger)
    assert len(commit) == 40 and dirty is False

    (ledger / "run").mkdir(parents=True)
    (ledger / "run" / "manifest.json").write_text("{}")
    assert git_state(tmp_path, exclude=ledger) == (commit, False)  # new ledger entries don't count
    assert git_state(tmp_path) == (commit, True)  # ... unless nothing is excluded

    (tmp_path / "code.py").write_text("x = 2\n")
    assert git_state(tmp_path, exclude=ledger) == (commit, True)  # a code change does


def test_dirty_tree_is_logged_and_warned_about(synth, tracker, monkeypatch):
    monkeypatch.setattr(workbench, "git_state", lambda repo, exclude=None: ("c" * 40, True))
    result = run_experiment(config(), synth, tracker)
    assert result.git_dirty is True
    assert any("uncommitted changes" in w for w in result.warnings)
    assert "DIRTY tree" in format_report(result)
    assert bool(ledger_frame(tracker)["git_dirty"].iloc[0]) is True


# ============================================================== cache message
def _incomplete(cache_dir) -> CacheIncompleteError:
    return CacheIncompleteError(cache_dir, "2004-01-01", "2024-12-31", ["AAPL", "MSFT"])


COMMAND = "python scripts/run_experiment.py experiments/idea.toml"


def test_cache_message_when_the_2004_2024_cache_exists(tmp_path):
    (tmp_path / ".quantlab" / "cache_2004_2024").mkdir(parents=True)
    text = cache_error_message(_incomplete(tmp_path / ".quantlab" / "cache"), COMMAND, home=tmp_path, windows=False)
    assert "never downloads" in text
    assert "~/.quantlab/cache_2004_2024 EXISTS on this machine" in text
    assert f"    QUANTLAB_CACHE_DIR=~/.quantlab/cache_2004_2024 {COMMAND}" in text.splitlines()
    assert "AAPL" in text


def test_cache_message_when_it_does_not_exist(tmp_path):
    text = cache_error_message(_incomplete(tmp_path / ".quantlab" / "cache"), COMMAND, home=tmp_path, windows=False)
    assert "~/.quantlab/cache_2004_2024 does NOT exist on this machine" in text
    assert f"QUANTLAB_CACHE_DIR=~/.quantlab/cache_2004_2024 {COMMAND}" in text


def test_cache_message_when_that_cache_is_the_incomplete_one(tmp_path):
    in_use = tmp_path / ".quantlab" / "cache_2004_2024"
    in_use.mkdir(parents=True)
    text = cache_error_message(_incomplete(in_use), COMMAND, home=tmp_path, windows=False)
    assert "is the cache in use and it is incomplete" in text
    assert "Rerun with" not in text


def test_cache_message_uses_powershell_syntax_on_windows(tmp_path):
    (tmp_path / ".quantlab" / "cache_2004_2024").mkdir(parents=True)
    text = cache_error_message(_incomplete(tmp_path / "other"), COMMAND, home=tmp_path, windows=True)
    assert f'$env:QUANTLAB_CACHE_DIR = "$HOME\\.quantlab\\cache_2004_2024"; {COMMAND}' in text


# ===================================================================== scripts
@pytest.fixture
def run_script(synth, tmp_path, monkeypatch):
    """scripts/run_experiment.py wired to the synthetic market and a temp ledger."""
    script = _load_script("run_experiment")
    monkeypatch.setattr(script, "check_cache_complete", lambda: None)
    monkeypatch.setattr(script, "load_warm_dataset", lambda: synth)
    monkeypatch.setattr(script, "LEDGER_ROOT", tmp_path / "ledger")
    return script


def _write_toml(tmp_path, **overrides) -> Path:
    path = tmp_path / "exp.toml"
    path.write_text("\n".join(f'{k} = "{v}"' for k, v in raw_config(**overrides).items()) + "\n")
    return path


def test_script_runs_a_config_end_to_end(run_script, tmp_path, capsys):
    run_script.main([str(_write_toml(tmp_path)), "--workers", "1"])
    out = capsys.readouterr().out
    assert "SCREEN ONLY, cannot confirm" in out
    assert "PASS" not in out
    assert HYPOTHESIS in out
    frame = ledger_frame(ExperimentTracker(tmp_path / "ledger"))
    assert list(frame["name"]) == ["reversal_test"]


def test_script_refuses_a_config_without_a_hypothesis_before_touching_data(run_script, tmp_path, monkeypatch):
    def must_not_run():
        raise AssertionError("the cache was checked before the config was validated")

    monkeypatch.setattr(run_script, "check_cache_complete", must_not_run)
    with pytest.raises(SystemExit) as info:
        run_script.main([str(_write_toml(tmp_path, hypothesis=None))])
    assert "refusing to run: 'hypothesis' is required" in str(info.value)
    assert not (tmp_path / "ledger").exists()


def test_script_refuses_a_full_run_while_the_rule_is_a_stub(run_script, tmp_path, monkeypatch):
    def stub(k):
        raise NotImplementedError("shuffles_for_full_run is not written yet: WORKBENCH_TODO.md part D")

    monkeypatch.setattr(significance, "shuffles_for_full_run", stub)
    with pytest.raises(SystemExit) as info:
        run_script.main([str(_write_toml(tmp_path, mode="full")), "--workers", "1"])
    assert "refusing to start a full run" in str(info.value)
    assert ledger_frame(ExperimentTracker(tmp_path / "ledger"), include_unfinished=True).empty


def test_script_prints_the_rerun_command_when_the_cache_is_incomplete(run_script, tmp_path, monkeypatch):
    def incomplete():
        raise _incomplete(tmp_path / "cache")

    monkeypatch.setattr(run_script, "check_cache_complete", incomplete)
    path = _write_toml(tmp_path)
    with pytest.raises(SystemExit) as info:
        run_script.main([str(path)])
    message = str(info.value)
    assert f"python scripts/run_experiment.py {path}" in message
    assert "QUANTLAB_CACHE_DIR" in message
    assert "on this machine" in message  # says whether ~/.quantlab/cache_2004_2024 exists
    assert not (tmp_path / "ledger").exists()


def test_show_ledger_script_prints_the_table(synth, tmp_path, monkeypatch, capsys):
    tracker = ExperimentTracker(tmp_path / "ledger")
    run_experiment(config(), synth, tracker)
    run_experiment(config(mode="full"), synth, tracker)
    script = _load_script("show_ledger")
    monkeypatch.setattr(script, "LEDGER_ROOT", tmp_path / "ledger")
    script.main([])
    out = capsys.readouterr().out
    assert "reversal_test" in out
    assert "adj_p" in out and "screen" in out
    assert "2 completed run(s)" in out
    assert "k (distinct hypotheses): 1" in out
    assert "not written yet" not in out


def test_show_ledger_script_with_only_a_failed_run(synth, tmp_path, monkeypatch, capsys):
    with monkeypatch.context() as patch:
        patch.setattr(workbench, "null_distribution", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            run_experiment(config(), synth, ExperimentTracker(tmp_path / "ledger"))
    script = _load_script("show_ledger")
    monkeypatch.setattr(script, "LEDGER_ROOT", tmp_path / "ledger")
    script.main(["--all"])
    out = capsys.readouterr().out
    assert "failed" in out
    assert "k (distinct hypotheses): 0" in out
