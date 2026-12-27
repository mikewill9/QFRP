"""Stocks that stop trading for good.

A bankrupt or acquired company's prices simply end. Its shares cannot be
sold any more, so the position has to be closed by a final cash settlement
instead of a trade. The caller says when the stock last traded and what its
holders got; :class:`~quantlab.backtest.engine.BacktestEngine` does the rest.

There is deliberately no default delisting return. Assuming one (for example
"paid the last price") would decide the result of every bankruptcy silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from quantlab.exceptions import BacktestError

__all__ = ["DelistedStock", "Delisting", "settlement_cash"]


@dataclass(frozen=True, slots=True)
class Delisting:
    """How one stock stopped trading.

    Attributes
    ----------
    last_trade_date:
        The last day the stock traded (a date string is converted).
    delisting_return:
        What happened to its value after that day, as a fraction of the last
        price: 0.0 = paid the last price, -1.0 = worthless, 0.25 = paid 25%
        more than the last price. Required; there is no default.
    """

    last_trade_date: pd.Timestamp
    delisting_return: float

    def __post_init__(self) -> None:
        date = pd.Timestamp(self.last_trade_date)
        if pd.isna(date) or date.tz is not None:
            raise BacktestError(
                f"last_trade_date must be a real, tz-naive date, got {self.last_trade_date!r}"
            )
        ret = float(self.delisting_return)
        if not math.isfinite(ret) or ret < -1.0:
            raise BacktestError(
                f"delisting_return must be finite and at least -1.0, got {self.delisting_return!r}"
            )
        # The dataclass is frozen, so the cleaned values are set this way.
        object.__setattr__(self, "last_trade_date", date)
        object.__setattr__(self, "delisting_return", ret)


@dataclass(frozen=True, slots=True)
class DelistedStock:
    """What the data says about a stock that stopped trading.

    The experiment runner takes these. The engine takes :class:`Delisting`,
    which always has a return, so an unknown outcome has to be filled in
    with the experiment's stated assumption first (:meth:`settled_at`).

    Attributes
    ----------
    last_trade_date:
        The last day the stock traded (a date string is converted).
    known_return:
        The delisting return if the data has it (same meaning as in
        :class:`Delisting`), or None if it is unknown. Required, so an
        unknown outcome is always said out loud.
    """

    last_trade_date: pd.Timestamp
    known_return: float | None

    def __post_init__(self) -> None:
        # Delisting does the checking; the 0.0 is thrown away.
        known = self.known_return
        checked = Delisting(self.last_trade_date, 0.0 if known is None else known)
        object.__setattr__(self, "last_trade_date", checked.last_trade_date)
        if known is not None:
            object.__setattr__(self, "known_return", checked.delisting_return)

    def settled_at(self, assumed_return: float | None) -> Delisting:
        """The :class:`Delisting` to use: the known return, else the assumed one."""
        ret = assumed_return if self.known_return is None else self.known_return
        if ret is None:
            raise BacktestError("this stock's delisting return is unknown and none was assumed")
        return Delisting(self.last_trade_date, ret)


# ---------------------------------------------------------------------------
# Checkpoint workbench-cp3, part E: written by hand by Michael (AI_USAGE.md
# records who did which part). The engine calls it once for every dead
# position it closes.
# ---------------------------------------------------------------------------
def settlement_cash(quantity: float, last_price: float, delisting_return: float) -> float:
    """The cash added to the account when a dead position closes.

    ``quantity`` is the number of shares held, negative for shorts.
    ``last_price`` is the price the position was last valued at.
    ``delisting_return`` is 0.0 if holders were paid the last price and -1.0
    if the shares became worthless.
    """
    final_price = last_price * (1 + delisting_return)
    return quantity * final_price
