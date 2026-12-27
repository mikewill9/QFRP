"""Stocks that stop trading: made-up prices only.

``settlement_cash`` is written by hand by Michael and has its own test file
(tests/test_settlement_cash.py). Here it is replaced by a fake that always
returns FAKE_CASH, so these tests check what the engine does around it (when
it is called, with what, and what happens to the result), not its formula.
The last section uses the real function.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.backtest import (
    BacktestEngine,
    Delisting,
    ExecutionSimulator,
    FillTiming,
    Order,
    Strategy,
    ZeroCommission,
    ZeroSlippage,
)
from quantlab.backtest import permutation as permutation_module
from quantlab.backtest import portfolio as portfolio_module
from quantlab.backtest.permutation import null_distribution
from quantlab.backtest.pipeline import PRICE_FACTOR_BUILDERS, normalization, run_ls_backtest
from quantlab.data import MarketDataset
from quantlab.exceptions import BacktestError

NAN = np.nan
FAKE_CASH = 1_234.0


def _fake_settlement_cash(quantity, last_price, delisting_return):
    return FAKE_CASH


@pytest.fixture
def settle_calls(monkeypatch):
    """Replace settlement_cash with the fake; returns the list of calls."""
    calls = []

    def fake(quantity, last_price, delisting_return):
        calls.append((quantity, last_price, delisting_return))
        return FAKE_CASH

    monkeypatch.setattr(portfolio_module, "settlement_cash", fake)
    return calls


def _dataset(closes: dict[str, list[float]]) -> MarketDataset:
    """Open = high = low = close, huge volume."""
    n = len(next(iter(closes.values())))
    close = pd.DataFrame(closes, index=pd.bdate_range("2022-01-03", periods=n), dtype=float)
    return MarketDataset(
        open=close.copy(), high=close.copy(), low=close.copy(), close=close, volume=close * 0 + 1e9
    )


class Scripted(Strategy):
    """Sends the orders listed for each bar: {bar: [(symbol, quantity), ...]}."""

    name = "scripted"

    def __init__(self, script: dict[int, list[tuple[str, float]]]) -> None:
        self.script = script

    def on_bar(self, context):
        return [Order(s, q, context.timestamp) for s, q in self.script.get(context.bar_index, [])]


def _run(ds, script, timing=FillTiming.NEXT_OPEN, **kwargs):
    execution = ExecutionSimulator(
        fill_timing=timing,
        slippage=ZeroSlippage(),
        commission=ZeroCommission(),
        max_participation=None,
    )
    return BacktestEngine(ds, Scripted(script), execution, 10_000, **kwargs).run()


def test_held_stock_whose_prices_end_is_not_silently_kept_forever():
    """The bug this checkpoint fixes.

    DEAD is bought on bar 1 and last trades on bar 2. The old engine skipped
    the sell order sent on bar 2 and carried the 100 shares at the bar 2
    price to the end of the data, without complaint.
    """
    ds = _dataset({"DEAD": [50, 50, 40, NAN, NAN, NAN], "LIVE": [10.0] * 6})
    with pytest.raises(BacktestError, match="DEAD.*no delistings entry"):
        _run(ds, {0: [("DEAD", 100)], 2: [("DEAD", -100)]})


# ------------------------------------------------------------- the settlement
@pytest.mark.parametrize("quantity", [100, -50])
def test_position_is_settled_on_the_first_bar_after_the_last_trade_date(settle_calls, quantity):
    ds = _dataset({"DEAD": [50, 50, 40, NAN, NAN, NAN], "LIVE": [10.0] * 6})
    result = _run(
        ds, {0: [("DEAD", quantity)]}, delistings={"DEAD": Delisting(ds.index[2], -0.5)}
    )
    # Called once, with the signed position and the last close.
    assert settle_calls == [(quantity, 40.0, -0.5)]
    assert result.positions["DEAD"].tolist() == [0, quantity, quantity, 0, 0, 0]
    # Bought (or shorted) at 50, so the cash before the settlement is known.
    after = 10_000 - quantity * 50 + FAKE_CASH
    assert result.equity_curve.iloc[3:].tolist() == [after] * 3
    # In the record as a settlement, not as a trade, and free of costs.
    assert result.settlements.to_dict("records") == [
        {
            "timestamp": ds.index[3],
            "symbol": "DEAD",
            "quantity": quantity,
            "last_price": 40.0,
            "delisting_return": -0.5,
            "cash": FAKE_CASH,
        }
    ]
    assert result.n_trades == 1
    assert result.total_costs == 0.0
    assert result.metadata["n_settlements"] == 1


def test_pending_orders_for_the_dead_stock_are_cancelled_and_others_fill(settle_calls):
    ds = _dataset({"DEAD": [50, 50, 40, NAN, NAN], "GONE": [5, 5, 5, NAN, NAN], "LIVE": [10.0] * 5})
    result = _run(
        ds,
        # On bar 2 nobody knows yet: sell DEAD, open GONE (never held), buy LIVE.
        {0: [("DEAD", 100)], 2: [("DEAD", -100), ("GONE", 7), ("LIVE", 3)]},
        delistings={"DEAD": Delisting(ds.index[2], 0.0), "GONE": Delisting(ds.index[2], 0.0)},
    )
    assert result.trades["symbol"].tolist() == ["DEAD", "LIVE"]
    assert result.trades["timestamp"].tolist() == [ds.index[1], ds.index[3]]
    assert len(settle_calls) == 1  # GONE was not held, so nothing to settle
    assert result.metadata["n_cancelled_delisted"] == 2
    assert result.metadata["n_skipped"] == 0


def test_same_close_timing_settles_on_the_same_bar(settle_calls):
    ds = _dataset({"DEAD": [50, 50, 40, NAN, NAN]})
    result = _run(
        ds,
        {0: [("DEAD", 100)]},
        timing=FillTiming.SAME_CLOSE,
        delistings={"DEAD": Delisting(ds.index[2], 0.0)},
    )
    assert result.positions["DEAD"].tolist() == [100, 100, 100, 0, 0]
    assert result.settlements["timestamp"].tolist() == [ds.index[3]]


def test_last_trade_date_between_bars_and_after_a_halt(settle_calls):
    # Halted after bar 1 and never reopened; delisted on the Saturday after
    # bar 4 (a Friday), so it settles on bar 5 (Monday) at the bar 1 price.
    ds = _dataset({"DEAD": [50, 48, NAN, NAN, NAN, NAN, NAN]})
    result = _run(ds, {0: [("DEAD", 10)]}, delistings={"DEAD": Delisting("2022-01-08", -1.0)})
    assert result.positions["DEAD"].tolist() == [0, 10, 10, 10, 10, 0, 0]
    assert settle_calls == [(10, 48.0, -1.0)]


def test_stock_that_trades_to_the_last_bar_is_never_settled(settle_calls):
    ds = _dataset({"AAA": [50, 50, 40]})
    result = _run(ds, {0: [("AAA", 10)]}, delistings={"AAA": Delisting(ds.index[-1], -1.0)})
    assert settle_calls == []
    assert result.positions["AAA"].iloc[-1] == 10


# ------------------------------------------------ prices that end, and halts
def test_prices_ending_is_fine_when_the_stock_is_not_held():
    ds = _dataset({"DEAD": [50, 50, 50, 40, NAN, NAN], "LIVE": [10.0] * 6})
    never_held = _run(ds, {0: [("LIVE", 1)]})
    sold_in_time = _run(ds, {0: [("DEAD", 10)], 2: [("DEAD", -10)]})
    assert never_held.n_trades == 1
    assert sold_in_time.n_trades == 2


def test_a_halt_is_not_a_delisting():
    """Prices come back, so the old behavior stays: old mark, skipped order."""
    ds = _dataset({"HALT": [50, 50, NAN, NAN, 30, 30]})
    result = _run(ds, {0: [("HALT", 100)], 2: [("HALT", -40)], 4: [("HALT", -100)]})
    assert result.positions["HALT"].tolist() == [0, 100, 100, 100, 100, 0]
    assert result.equity_curve.tolist() == [10_000, 10_000, 10_000, 10_000, 8_000, 8_000]
    assert result.metadata["n_skipped"] == 1
    assert result.settlements.empty


# ---------------------------------------------------- the long/short backtest
def _scores(ds):
    return normalization().transform(PRICE_FACTOR_BUILDERS["st_reversal"]().compute(ds))


def _killed(ds: MarketDataset, last_bar: dict[str, int]) -> MarketDataset:
    """Copy of ``ds`` where each symbol has no data after its last bar."""
    ds = ds.copy()
    for symbol, bar in last_bar.items():
        for frame in ds.fields.values():
            frame.loc[ds.index[bar + 1] :, symbol] = NAN
    return ds


def _bars_held(result, symbol):
    return np.flatnonzero(result.positions[symbol].to_numpy())


@pytest.mark.parametrize("delisting_return", [0.0, -1.0])
@pytest.mark.parametrize("orders_fill", ["on the last trade date", "the bar after"])
def test_nothing_before_the_settlement_depends_on_the_delisting(
    synth, settle_calls, orders_fill, delisting_return
):
    """No lookahead: the same market with and without the stock dying.

    Scores are recomputed on the market where it dies, so the factor is
    covered too, not only the engine.
    """
    alive = run_ls_backtest(_scores(synth), synth)
    symbol = "SYN003"
    held = _bars_held(alive, symbol)
    # The two risky days to die on: orders filling that very day (they must
    # still fill), or orders sent at its close (nobody knows yet).
    fill_bars = set(synth.index.get_indexer(alive.trades["timestamp"]))
    offset = 0 if orders_fill == "on the last trade date" else 1
    last = next(int(b) for b in held if b > 200 and int(b) + offset in fill_bars)

    dead_ds = _killed(synth, {symbol: last})
    dead = run_ls_backtest(
        _scores(dead_ds),
        dead_ds,
        delistings={symbol: Delisting(synth.index[last], delisting_return)},
    )
    assert len(settle_calls) == 1
    upto = slice(None, synth.index[last])
    pd.testing.assert_series_equal(
        alive.equity_curve.loc[upto], dead.equity_curve.loc[upto], check_exact=True
    )
    pd.testing.assert_series_equal(
        alive.costs_paid.loc[upto], dead.costs_paid.loc[upto], check_exact=True
    )
    for name in ("positions", "weights"):
        pd.testing.assert_frame_equal(
            getattr(alive, name).loc[upto], getattr(dead, name).loc[upto], check_exact=True
        )
    # ... and it did matter afterwards, so the comparison is not empty.
    assert not alive.equity_curve.equals(dead.equity_curve)
    assert (dead.positions[symbol].iloc[last + 1 :] == 0).all()


def test_no_delistings_and_unreached_delistings_change_nothing(synth):
    signal = _scores(synth)
    base = run_ls_backtest(signal, synth)
    unreached = {synth.symbols[0]: Delisting(synth.index[-1], -1.0)}
    for delistings in ({}, unreached):
        other = run_ls_backtest(signal, synth, delistings=delistings)
        assert other.equity_curve.equals(base.equity_curve)
        assert other.positions.equals(base.positions)
        assert other.trades.drop(columns="order_id").equals(base.trades.drop(columns="order_id"))
    assert "n_settlements" not in base.metadata


# ----------------------------------------------------------- the shuffle test
_real_init_null_worker = permutation_module._init_null_worker


def _init_worker_with_fake_settlement(*args):
    """Worker processes do not see a monkeypatch, so patch inside each one."""
    portfolio_module.settlement_cash = _fake_settlement_cash
    _real_init_null_worker(*args)


def test_shuffles_get_the_delistings_with_one_worker_and_with_two(synth, monkeypatch):
    # Half the stocks die at different times, so every shuffle holds some.
    last_bar = {symbol: 200 + 20 * i for i, symbol in enumerate(synth.symbols[:6])}
    ds = _killed(synth, last_bar)
    zscores = _scores(ds)
    delistings = {s: Delisting(ds.index[bar], -0.3) for s, bar in last_bar.items()}

    for workers in (1, 2):  # without entries the engine refuses, in workers too
        with pytest.raises(BacktestError, match="no delistings entry"):
            null_distribution(zscores, ds, [1, 2], 4, workers=workers)

    monkeypatch.setattr(portfolio_module, "settlement_cash", _fake_settlement_cash)
    monkeypatch.setattr(
        permutation_module, "_init_null_worker", _init_worker_with_fake_settlement
    )
    serial = null_distribution(zscores, ds, [1, 2], 4, workers=1, delistings=delistings)
    parallel = null_distribution(zscores, ds, [1, 2], 4, workers=2, delistings=delistings)
    assert np.isfinite(serial[0]).all()
    assert np.array_equal(serial[0], parallel[0])
    assert np.array_equal(serial[1], parallel[1])


# ---------------------------------------------------------------- bad inputs
def test_the_caller_has_to_choose_a_delisting_return():
    with pytest.raises(TypeError):
        Delisting("2022-01-05")


@pytest.mark.parametrize(
    ("date", "ret"),
    [("2022-01-05", NAN), ("2022-01-05", -1.01), ("2022-01-05", np.inf), (pd.NaT, 0.0)],
)
def test_impossible_delistings_are_rejected(date, ret):
    with pytest.raises(BacktestError):
        Delisting(date, ret)


def test_delistings_that_contradict_the_data_are_rejected():
    ds = _dataset({"AAA": [50, 50, 40]})
    with pytest.raises(BacktestError, match="outside the dataset: TYPO"):
        _run(ds, {}, delistings={"TYPO": Delisting(ds.index[1], 0.0)})
    with pytest.raises(BacktestError, match="still has prices up to 2022-01-05"):
        _run(ds, {}, delistings={"AAA": Delisting(ds.index[1], 0.0)})


# ------------------------------------------------- with the real settlement_cash
@pytest.mark.parametrize(
    ("quantity", "final_equity"),
    [
        # Buy 100 at 50: cash 10,000 - 5,000 = 5,000. The last close is 40 and
        # holders get half of it, 20 a share: 5,000 + 2,000.
        (100, 7_000.0),
        # Short 100 at 50: cash 10,000 + 5,000 = 15,000. Closing the short
        # costs 20 a share: 15,000 - 2,000.
        (-100, 13_000.0),
    ],
)
def test_final_equity_by_hand_long_and_short(quantity, final_equity):
    ds = _dataset({"DEAD": [50, 50, 40, NAN, NAN], "LIVE": [10.0] * 5})
    result = _run(
        ds, {0: [("DEAD", quantity)]}, delistings={"DEAD": Delisting(ds.index[2], -0.5)}
    )
    # At the last close of 40, the long has lost 1,000 and the short has made 1,000.
    assert result.equity_curve.iloc[2] == 10_000 - quantity * 10
    assert result.final_equity == pytest.approx(final_equity)
    assert result.metadata["n_held_delisted_at_end"] == 0


def test_held_with_its_last_trade_on_the_final_bar_is_counted_not_settled():
    ds = _dataset({"DEAD": [50, 50, 40], "SOLD": [50, 50, 40], "LIVE": [10.0] * 3})
    script = {0: [("DEAD", 100), ("LIVE", 10)]}
    base = _run(ds, script)
    final = Delisting(ds.index[2], -1.0)
    result = _run(ds, script, delistings={"DEAD": final, "SOLD": final})
    assert result.equity_curve.equals(base.equity_curve)  # still at its last price
    assert result.metadata["n_held_delisted_at_end"] == 1  # SOLD was never held
    assert result.metadata["n_settlements"] == 0
    assert "n_held_delisted_at_end" not in base.metadata
    # Trading beyond the end of the data is not dying on its last bar.
    later = _run(ds, script, delistings={"DEAD": Delisting("2022-03-01", -1.0)})
    assert later.metadata["n_held_delisted_at_end"] == 0
