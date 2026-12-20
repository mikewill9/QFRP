"""52-week-high proximity. Research workbench part B: Michael writes this.

The idea: how close is a stock to its highest close of the past year?

    score = today's close / highest close over the trailing ``window`` bars

A stock at its one-year high scores 1.0; one that has fallen 30% from it
scores 0.7. Higher = more attractive (the Factor convention), so this bets
that stocks near their highs keep doing well.

WORKBENCH_TODO.md part B explains what to write, the lookahead trap, and
the warm-up rows. If you pick a different factor idea, rename this file and
the class, and change the name in ``register_factor`` below.
"""

from __future__ import annotations

from quantlab.data.dataset import MarketDataset
from quantlab.research.factors.base import Factor
from quantlab.research.factors.registry import register_factor
from quantlab.types import WideFrame

__all__ = ["FiftyTwoWeekHigh"]


class FiftyTwoWeekHigh(Factor):
    """Close divided by the highest close of the trailing ``window`` bars."""

    name = "high_52w"

    def __init__(self, window: int = 252) -> None:
        # >>> MICHAEL: write this by hand (WORKBENCH_TODO.md, part B)
        raise NotImplementedError("FiftyTwoWeekHigh is not written yet: WORKBENCH_TODO.md part B")

    def compute(self, dataset: MarketDataset) -> WideFrame:
        # >>> MICHAEL: write this by hand (WORKBENCH_TODO.md, part B)
        raise NotImplementedError("FiftyTwoWeekHigh is not written yet: WORKBENCH_TODO.md part B")


# Makes the factor available to the experiment runner as factor = "high_52w".
register_factor("high_52w", lambda: FiftyTwoWeekHigh(window=252))
