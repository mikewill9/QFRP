"""The experiment runner with stocks that stop trading. Made-up prices only.

run_experiment refuses a delisting_return if count_hypotheses does not count
it. It does since workbench-cp4 (WORKBENCH_TODO.md, part G), and the check
stays as a safeguard. Tests that need such a run skip the check with
``gate_open``, so they do not depend on count_hypotheses.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantlab.analytics import significance
from quantlab.analytics.significance import permutation_pvalue
from quantlab.backtest import DelistedStock, Delisting, workbench
from quantlab.backtest.permutation import DEFAULT_BASE_SEED, config_entropy, null_distribution
from quantlab.backtest.pipeline import PRICE_FACTOR_BUILDERS, normalization, run_ls_backtest
from quantlab.backtest.workbench import (
    LEDGER_COLUMNS,
    SIDE_CHECK_ONLY,
    format_ledger,
    format_report,
    ledger_frame,
    ledger_verdicts,
    load_config,
    parse_config,
    run_experiment,
)
from quantlab.data import MarketDataset
from quantlab.exceptions import BacktestError, ConfigError
from quantlab.research.experiments import ExperimentTracker

START, END = "2021-01-01", "2021-12-31"


def config(**overrides):
    raw = {
        "name": "delisting_test",
        "factor": "st_reversal",
        "start": START,
        "end": END,
        "mode": "full",
        "hypothesis": "Losers bounce back, even counting the ones that die.",
    }
    return parse_config({**raw, **overrides})


@pytest.fixture
def tracker(tmp_path) -> ExperimentTracker:
    return ExperimentTracker(tmp_path / "ledger")


@pytest.fixture(autouse=True)
def few_shuffles(monkeypatch):
    monkeypatch.setattr(workbench, "QUICK_SHUFFLES", 4)
    monkeypatch.setattr(significance, "shuffles_for_full_run", lambda k: 6)
    monkeypatch.setattr(significance, "min_shuffles_to_pass", lambda k, alpha=0.05: 1)


@pytest.fixture
def gate_open(monkeypatch):
    monkeypatch.setattr(workbench, "_count_sees_delisting_return", lambda: True)


def kill(ds: MarketDataset, last_dates: dict[str, pd.Timestamp]) -> MarketDataset:
    """No prices for each symbol after its last date."""
    frames = {name: getattr(ds, name).copy() for name in ("open", "high", "low", "close", "volume")}
    for frame in frames.values():
        for symbol, last in last_dates.items():
            frame.loc[frame.index > last, symbol] = np.nan
    return replace(ds, **frames)


@pytest.fixture
def market(synth):
    """Six of the 12 stocks die during 2021. Two outcomes are known."""
    days = synth.between(START, END).index
    last = {symbol: days[40 + 25 * i] for i, symbol in enumerate(synth.symbols[:6])}
    known = {synth.symbols[0]: 0.25, synth.symbols[3]: -0.9}
    stocks = {s: DelistedStock(day, known.get(s)) for s, day in last.items()}
    return kill(synth, last), stocks


def by_hand(stocks, assumed) -> dict[str, Delisting]:
    return {
        s: Delisting(d.last_trade_date, assumed if d.known_return is None else d.known_return)
        for s, d in stocks.items()
    }


# ===================================================================== config
def test_config_without_the_new_fields_assumes_nothing():
    assert (config().delisting_return, config().delisting_side_checks) == (None, ())


def test_config_reads_the_new_fields_from_toml(tmp_path):
    path = tmp_path / "exp.toml"
    path.write_text(
        'name = "x"\nfactor = "st_reversal"\nperiod = "2015_2019"\nmode = "quick"\n'
        'hypothesis = "h"\ndelisting_return = -0.3\ndelisting_side_checks = [-1, 0.0]\n'
    )
    cfg = load_config(path)
    assert (cfg.delisting_return, cfg.delisting_side_checks) == (-0.3, (-1.0, 0.0))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"delisting_return": "-0.3"}, "takes numbers"),
        ({"delisting_return": True}, "takes numbers"),
        ({"delisting_return": -1.01}, "at least -1.0"),
        ({"delisting_return": math.nan}, "finite"),
        ({"delisting_return": -0.3, "delisting_side_checks": -1.0}, "must be a list"),
        ({"delisting_return": -0.3, "delisting_side_checks": [math.inf]}, "finite"),
        ({"delisting_side_checks": [-1.0]}, "needs a 'delisting_return'"),
        ({"delisting_return": -0.3, "delisting_side_checks": [-1.0, -0.3]}, "must not repeat"),
        ({"delisting_return": -0.3, "delisting_side_checks": [-1, -1.0]}, "must not repeat"),
    ],
)
def test_bad_delisting_fields_raise(overrides, message):
    with pytest.raises(ConfigError, match=message):
        config(**overrides)


def test_a_known_or_unknown_outcome_has_to_be_said():
    with pytest.raises(TypeError):
        DelistedStock("2021-03-01")
    with pytest.raises(BacktestError, match="at least -1.0"):
        DelistedStock("2021-03-01", -1.5)
    with pytest.raises(BacktestError, match="unknown and none was assumed"):
        DelistedStock("2021-03-01", None).settled_at(None)


# ================================================== when is an assumption needed?
def test_unknown_outcome_without_an_assumption_is_refused(market, tracker, gate_open):
    ds, stocks = market
    with pytest.raises(ConfigError, match=r"4 stock\(s\).*no default"):
        run_experiment(config(), ds, tracker, delistings=stocks)
    assert tracker.runs().empty


def test_an_assumption_nothing_uses_is_refused(market, synth, tracker, gate_open):
    ds, stocks = market
    cfg = config(delisting_return=-0.3)
    all_known = {s: DelistedStock(d.last_trade_date, -0.5) for s, d in stocks.items()}
    with pytest.raises(ConfigError, match="would change nothing"):
        run_experiment(cfg, synth, tracker)  # no delisted stocks at all
    with pytest.raises(ConfigError, match="would change nothing"):
        run_experiment(cfg, ds, tracker, delistings=all_known)
    assert tracker.runs().empty
    # The known ones need no assumption.
    assert run_experiment(config(), ds, tracker, delistings=all_known).n_delisted == 6


def test_only_deaths_inside_the_window_need_an_assumption(synth, tracker, gate_open):
    before, after = synth.symbols[:2]
    last = {before: synth.index[150], after: pd.Timestamp("2021-11-30")}
    stocks = {s: DelistedStock(day, None) for s, day in last.items()}
    cfg = config(end="2021-10-29")
    ds = kill(synth, last)
    result = run_experiment(cfg, ds, tracker, delistings=stocks)  # no assumption needed
    assert (result.n_delisted, result.n_delisted_unknown) == (0, 0)
    with pytest.raises(ConfigError, match="would change nothing"):
        run_experiment(replace(cfg, delisting_return=-0.3), ds, tracker, delistings=stocks)


def test_delistings_that_contradict_the_data_log_nothing(synth, tracker, gate_open):
    cfg = config(delisting_return=-0.3)
    with pytest.raises(ConfigError, match="outside the dataset: TYPO"):
        run_experiment(cfg, synth, tracker, delistings={"TYPO": DelistedStock("2021-03-01", None)})
    alive = {synth.symbols[0]: DelistedStock("2021-03-01", None)}
    with pytest.raises(ConfigError, match="still has prices up to 2021-12-31"):
        run_experiment(cfg, synth, tracker, delistings=alive)
    assert tracker.runs().empty


def test_refused_while_count_hypotheses_ignores_the_delisting_return(market, tracker, monkeypatch):
    ds, stocks = market
    monkeypatch.setattr(significance, "count_hypotheses", lambda runs: 1)
    with pytest.raises(ConfigError, match="WORKBENCH_TODO.md part G"):
        run_experiment(config(delisting_return=-0.3), ds, tracker, delistings=stocks)
    assert tracker.runs().empty


# ================================================================ the numbers
def test_main_run_and_side_checks_match_an_independent_computation(market, tracker, gate_open):
    ds, stocks = market
    cfg = config(delisting_return=-0.3, delisting_side_checks=[-1.0, 0.0])
    result = run_experiment(cfg, ds, tracker, delistings=stocks)

    window = ds.between(START, END)
    scores = workbench.drop_dead_scores(PRICE_FACTOR_BUILDERS["st_reversal"]().compute(ds), ds.close)
    zscores = normalization().transform(scores).loc[window.index]
    entropy = config_entropy(DEFAULT_BASE_SEED, "st_reversal", f"{START}_{END}")

    def expected(assumed, n):
        delistings = by_hand(stocks, assumed)  # known returns stay, in side checks too
        real = run_ls_backtest(zscores, window, frictionless=True, delistings=delistings)
        sharpe = float(real.summary()["sharpe"])
        null, _ = null_distribution(zscores, window, entropy, n, delistings=delistings)
        return sharpe, null, permutation_pvalue(sharpe, null)[0]

    sharpe, null, p = expected(-0.3, 6)
    assert (result.sharpe_gross, result.p_value) == (sharpe, p)
    assert np.array_equal(result.null_sharpes, null)
    costed = run_ls_backtest(zscores, window, delistings=by_hand(stocks, -0.3))
    assert result.sharpe_costed[1.0] == float(costed.summary()["sharpe"])
    for check, assumed in zip(result.side_checks, [-1.0, 0.0], strict=True):
        sharpe, _, p = expected(assumed, 4)
        assert (check.delisting_return, check.n_shuffles) == (assumed, 4)
        assert (check.sharpe_gross, check.p_value) == (sharpe, p)
    # The assumption matters here, so the equalities above are not empty.
    assert len({result.sharpe_gross, *(c.sharpe_gross for c in result.side_checks)}) == 3


def test_real_backtests_and_shuffles_get_the_same_delistings(market, tracker, monkeypatch, gate_open):
    ds, stocks = market
    seen = []
    for name in ("run_ls_backtest", "null_distribution"):
        real = getattr(workbench, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            seen.append((_name, kwargs["delistings"]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(workbench, name, spy)
    cfg = config(delisting_return=-0.3, delisting_side_checks=[-1.0])
    run_experiment(cfg, ds, tracker, delistings=stocks)
    main, side = by_hand(stocks, -0.3), by_hand(stocks, -1.0)
    assert [d for name, d in seen if name == "null_distribution"] == [side, main]
    assert [d for name, d in seen if name == "run_ls_backtest"] == [main] * 4 + [side]


def test_two_workers_give_the_same_numbers(market, tracker, gate_open):
    ds, stocks = market
    cfg = config(delisting_return=-0.3, delisting_side_checks=[-1.0])
    one = run_experiment(cfg, ds, tracker, delistings=stocks, workers=1)
    two = run_experiment(cfg, ds, tracker, delistings=stocks, workers=2)
    assert np.array_equal(one.null_sharpes, two.null_sharpes)
    assert one.side_checks == two.side_checks


def test_dead_scores_are_dropped_from_the_raw_scores(market, tracker, monkeypatch, gate_open):
    """The hook for part F: raw factor scores and closes, on the full history."""
    ds, stocks = market
    seen = []

    def spy(scores, close):
        seen.append((scores, close))
        return scores

    monkeypatch.setattr(workbench, "drop_dead_scores", spy)
    run_experiment(config(delisting_return=-0.3), ds, tracker, delistings=stocks)
    ((scores, close),) = seen
    pd.testing.assert_frame_equal(scores, PRICE_FACTOR_BUILDERS["st_reversal"]().compute(ds))
    pd.testing.assert_frame_equal(close, ds.close)


# ================================================================= the ledger
def test_side_checks_are_logged_in_the_same_run_and_cannot_pass(
    market, tracker, monkeypatch, gate_open
):
    ds, stocks = market
    # Every p-value is as good as it gets, but only the main one may pass.
    monkeypatch.setattr(significance, "permutation_pvalue", lambda real, null: (0.0001, 0))
    cfg = config(delisting_return=-0.3, delisting_side_checks=[-1.0, 0.0])
    lines: list[str] = []
    result = run_experiment(cfg, ds, tracker, delistings=stocks, echo=lines.append)

    frame = ledger_frame(tracker)
    assert len(frame) == 1  # one run, so one hypothesis ...
    assert significance.count_hypotheses(frame) == result.k == 1  # ... whatever was side checked
    assert frame["delisting_return"].tolist() == [-0.3]
    assert ledger_verdicts(frame, 1)["verdict"].tolist() == ["PASS"]

    manifest = json.loads((tracker.root / cfg.name / result.run_id / "manifest.json").read_text())
    assert manifest["config"]["delisting_return"] == -0.3
    assert manifest["config"]["delisting_side_checks"] == [-1.0, 0.0]
    assert manifest["config"]["delisting_side_checks_label"] == "SIDE CHECK, cannot confirm"
    assert manifest["config"]["n_delisted"] == 6
    assert manifest["config"]["n_delisted_unknown"] == 4
    for check in result.side_checks:
        key = f"side_check[{check.delisting_return}]"
        assert manifest["metrics"][f"{key}.sharpe_gross"] == check.sharpe_gross
        assert manifest["metrics"][f"{key}.p_value"] == check.p_value

    report = format_report(result)
    side_lines = [line for line in report.splitlines() if line.startswith(SIDE_CHECK_ONLY)]
    assert len(side_lines) == 2
    assert not any("PASS" in line for line in side_lines)
    assert report.count("Verdict:") == 1
    assert "2 with a known return, 4 unknown, assumed -0.3 (the main assumption)" in report
    assert "survivors-only" not in report
    assert any("main delisting assumption: -0.3" in line for line in lines)  # before the run


def test_a_crashed_side_check_leaves_no_p_value_behind(market, tracker, monkeypatch, gate_open):
    ds, stocks = market
    monkeypatch.setattr(workbench, "_side_check", lambda *args: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run_experiment(
            config(delisting_return=-0.3, delisting_side_checks=[-1.0]), ds, tracker, delistings=stocks
        )
    assert ledger_frame(tracker).empty
    assert "metric.p_value" not in tracker.runs()


def test_a_run_without_delistings_is_logged_as_before(synth, tracker):
    result = run_experiment(config(), synth, tracker)
    manifest = json.loads(
        (tracker.root / "delisting_test" / result.run_id / "manifest.json").read_text()
    )
    text = json.dumps(manifest).replace("delisting_test", "").replace(config().hypothesis, "")
    assert "delist" not in text and "side_check" not in text
    frame = ledger_frame(tracker)
    assert "delisting_return" in LEDGER_COLUMNS and frame["delisting_return"].isna().all()
    assert "delisting_return" in format_ledger(frame, k=1).splitlines()[0]
    assert "Delistings" not in format_report(result)


# ================================================== last trade on the final bar
def test_dying_on_the_final_bar_is_counted_and_warned_about(synth, tracker, gate_open):
    """Six stocks last trade on the window's last day: nothing is settled."""
    final = synth.index[-1]
    stocks = {s: DelistedStock(final, None) for s in synth.symbols[:6]}
    plain = run_experiment(config(), synth, tracker)
    result = run_experiment(config(delisting_return=-1.0), synth, tracker, delistings=stocks)
    # The numbers are as they were ...
    assert result.sharpe_gross == plain.sharpe_gross
    assert np.array_equal(result.null_sharpes, plain.null_sharpes)
    # ... but the reader is told.
    metrics = tracker.get_run("delisting_test", result.run_id).metrics
    held = int(metrics["n_held_delisted_at_end"])
    assert 1 <= held <= 6
    assert f"WARNING: {held} stock(s) held at the end last traded on the final day" in format_report(result)
    assert not any("final day" in w for w in plain.warnings)
