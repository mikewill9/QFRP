"""Event-driven backtest engine.

Per-bar loop (``NEXT_OPEN`` timing, the default):

1. Fill orders queued at the previous close against this bar's **open**.
2. Mark the portfolio to this bar's **close**; record equity, weights,
   positions, and costs.
3. Emit the bar to the strategy; queue any returned orders for the next
   bar's open.

Orders generated on the final bar never fill (there is no next open) and
are reported in ``metadata["expired_orders"]``. With ``SAME_CLOSE`` timing,
step 3's orders are filled immediately at this bar's close and the mark is
refreshed; that timing is optimistic by construction and intended only for
quick comparisons.

Stocks that stop trading (``delistings``): on the first bar after a stock's
last trade date, before step 1, its pending orders are cancelled and any
position is settled in cash. Nothing before that bar uses the delisting, and
the strategy is never told about it, so there is no lookahead. A held stock
whose prices end with no delistings entry raises instead of being carried at
a stale price. A gap where prices come back later is a halt: the position is
kept at its old mark and orders are skipped until trading resumes.

A stock whose last trade is on the final bar would be settled on the bar
after it, which does not exist. If it is still held it keeps its last price,
and ``metadata["n_held_delisted_at_end"]`` counts it.

The volatility estimate a fill "knows" at bar ``t`` is precomputed with a
one-bar shift, so it uses data through ``t-1`` only; participation caps and
impact use the fill bar's own volume, the standard daily-bar treatment.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from quantlab.backtest.delisting import Delisting
from quantlab.backtest.execution import ExecutionSimulator, FillTiming
from quantlab.backtest.orders import Order
from quantlab.backtest.portfolio import Portfolio
from quantlab.backtest.results import BacktestResult
from quantlab.backtest.strategy import BarContext, Strategy
from quantlab.data.dataset import MarketDataset
from quantlab.exceptions import BacktestError
from quantlab.log import get_logger

__all__ = ["BacktestEngine"]

logger = get_logger(__name__)

_SIGMA_WINDOW = 63


def _last_priced_bars(dataset: MarketDataset) -> dict[str, int]:
    """Bar number of each symbol's last tradable price (-1 = never priced)."""
    priced = ((dataset.open > 0) | (dataset.close > 0)).to_numpy()  # NaN > 0 is False
    last = np.where(priced.any(axis=0), len(priced) - 1 - priced[::-1].argmax(axis=0), -1)
    return dict(zip(dataset.symbols, last.tolist(), strict=True))


class BacktestEngine:
    """Run one strategy over one dataset with one execution model.

    ``delistings`` maps a symbol to its :class:`Delisting` (last trade date
    and delisting return). It is needed for every stock that is still held
    when its prices end before the data does.
    """

    def __init__(
        self,
        dataset: MarketDataset,
        strategy: Strategy,
        execution: ExecutionSimulator | None = None,
        initial_capital: float = 1_000_000.0,
        delistings: Mapping[str, Delisting] | None = None,
    ) -> None:
        if dataset.n_periods < 2:
            raise BacktestError("Dataset must contain at least 2 bars")
        self.dataset = dataset
        self.strategy = strategy
        self.execution = execution if execution is not None else ExecutionSimulator()
        self.initial_capital = float(initial_capital)
        self.delistings = dict(delistings or {})
        self._settle_at, self._ends_at = self._delisting_schedule()

    def _delisting_schedule(self) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
        """Bar -> symbols to settle there, and bar -> symbols whose prices
        have just ended with no delistings entry."""
        index = self.dataset.index
        last_priced = _last_priced_bars(self.dataset)
        settle_at: dict[int, list[str]] = {}
        for symbol, delisting in self.delistings.items():
            if symbol not in last_priced:
                raise BacktestError(f"delistings names a symbol outside the dataset: {symbol}")
            first_bar_after = int(index.searchsorted(delisting.last_trade_date, side="right"))
            if last_priced[symbol] >= first_bar_after:
                raise BacktestError(
                    f"{symbol} is delisted after {delisting.last_trade_date.date()} but still "
                    f"has prices up to {index[last_priced[symbol]].date()}"
                )
            settle_at.setdefault(first_bar_after, []).append(symbol)
        ends_at: dict[int, list[str]] = {}
        for symbol, bar in last_priced.items():
            if symbol not in self.delistings:
                ends_at.setdefault(bar + 1, []).append(symbol)
        return settle_at, ends_at

    # ------------------------------------------------------------------ run
    def run(self) -> BacktestResult:
        ds = self.dataset
        index = ds.index
        n_t, n_sym = ds.n_periods, ds.n_symbols
        opens, closes, volumes = ds.open, ds.close, ds.volume

        # Impact inputs known strictly before each bar (shifted by one).
        rets = ds.returns(method="log")
        sigma = rets.rolling(_SIGMA_WINDOW, min_periods=20).std().shift(1)

        portfolio = Portfolio(self.initial_capital)
        self.strategy.on_start(ds)

        equity = np.empty(n_t)
        costs = np.zeros(n_t)
        weights_arr = np.zeros((n_t, n_sym))
        positions_arr = np.zeros((n_t, n_sym))
        col_of = {s: j for j, s in enumerate(ds.symbols)}

        pending: list[Order] = []
        next_open = self.execution.fill_timing is FillTiming.NEXT_OPEN
        n_orders = n_fills = n_skipped = n_cancelled = 0

        for i in range(n_t):
            ts = index[i]

            # 0. Stocks whose last trade date has just passed.
            for sym in self._ends_at.get(i, ()):
                if portfolio.position(sym) != 0.0:
                    raise BacktestError(
                        f"{sym} is held but its prices end on {index[i - 1].date()}, before the "
                        "data does, and it has no delistings entry. Pass delistings={symbol: "
                        "Delisting(last_trade_date, delisting_return)} to say what happened to it"
                    )
            if i in self._settle_at:
                dead = self._settle_at[i]
                alive = [o for o in pending if o.symbol not in dead]
                n_cancelled += len(pending) - len(alive)
                pending = alive
                for sym in dead:
                    if portfolio.position(sym) != 0.0:
                        portfolio.settle(sym, self.delistings[sym].delisting_return, ts)

            # 1. Fill orders queued at the previous close at today's open.
            if next_open and pending:
                fills, skipped = self.execution.execute(
                    pending, ts,
                    prices=opens.iloc[i],
                    volumes=volumes.iloc[i],
                    sigmas=sigma.iloc[i],
                )
                for f in fills:
                    portfolio.apply_fill(f)
                    costs[i] += f.commission + f.slippage_cost
                n_fills += len(fills)
                n_skipped += len(skipped)
                pending = []

            # 2. Mark to the close and snapshot state.
            portfolio.mark_to_market(closes.iloc[i])
            ctx = BarContext(
                timestamp=ts,
                bar_index=i,
                open_prices=opens.iloc[i],
                close_prices=closes.iloc[i],
                portfolio=portfolio,
                dataset=ds,
            )

            # 3. Strategy reacts to the completed bar.
            orders = self.strategy.on_bar(ctx) or []
            n_orders += len(orders)

            if orders and not next_open:
                fills, skipped = self.execution.execute(
                    orders, ts,
                    prices=closes.iloc[i],
                    volumes=volumes.iloc[i],
                    sigmas=sigma.iloc[i],
                )
                for f in fills:
                    portfolio.apply_fill(f)
                    costs[i] += f.commission + f.slippage_cost
                n_fills += len(fills)
                n_skipped += len(skipped)
                portfolio.mark_to_market(closes.iloc[i])
            elif orders:
                pending = list(orders)

            equity[i] = portfolio.equity
            for sym, qty in portfolio.positions.items():
                positions_arr[i, col_of[sym]] = qty
            eq = equity[i]
            if eq <= 0:
                raise BacktestError(
                    f"Equity went non-positive ({eq:,.2f}) on {ts.date()}; "
                    "the book is insolvent under these costs/weights"
                )
            w = portfolio.weights()
            for sym, wv in w.items():
                weights_arr[i, col_of[sym]] = wv

        equity_curve = pd.Series(equity, index=index, name="equity")
        prev = equity_curve.shift(1)
        prev.iloc[0] = self.initial_capital
        returns = (equity_curve / prev - 1.0).rename("returns")

        metadata: dict[str, Any] = {
            "strategy": self.strategy.name,
            "fill_timing": self.execution.fill_timing.value,
            "max_participation": self.execution.max_participation,
            "slippage_model": type(self.execution.slippage).__name__,
            "commission_model": type(self.execution.commission).__name__,
            "n_orders": n_orders,
            "n_fills": n_fills,
            "n_skipped": n_skipped,
            "expired_orders": len(pending),
        }
        if self.delistings:
            metadata["n_settlements"] = len(portfolio.ledger.settlements)
            metadata["n_cancelled_delisted"] = n_cancelled
            metadata["n_held_delisted_at_end"] = sum(
                portfolio.position(sym) != 0.0
                for sym in self._settle_at.get(n_t, ())  # settled after the data ends ...
                if self.delistings[sym].last_trade_date.normalize() <= index[-1].normalize()
            )  # ... and not still trading then
        logger.info(
            "backtest complete: %d bars, %d fills, final equity %.2f",
            n_t, n_fills, equity[-1],
        )
        return BacktestResult(
            equity_curve=equity_curve,
            returns=returns,
            weights=pd.DataFrame(weights_arr, index=index, columns=ds.symbols),
            positions=pd.DataFrame(positions_arr, index=index, columns=ds.symbols),
            trades=portfolio.ledger.to_frame(),
            costs_paid=pd.Series(costs, index=index, name="costs"),
            initial_capital=self.initial_capital,
            metadata=metadata,
            settlements=portfolio.ledger.settlements_to_frame(),
        )
