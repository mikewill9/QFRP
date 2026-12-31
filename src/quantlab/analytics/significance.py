import numpy as np
import pandas as pd


def permute_within_date(zscores: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Shuffle one date's z-scores across stocks, leaving NaN entries in place."""
    out = zscores.copy()
    mask = zscores.notna()
    values = zscores[mask].to_numpy()
    if len(values) <= 1:
        return out
    out[mask] = rng.permutation(values)
    return out


def permutation_pvalue(real_sharpe: float, null_sharpes: np.ndarray) -> tuple[float, int]:
    """One-sided p-value: share of null Sharpes at least as large as the real one.

    Uses (count+1)/(n+1) so the p-value is never exactly zero.
    NaN null Sharpes are dropped, and the number dropped is returned.
    """
    if np.isnan(real_sharpe):
        raise ValueError("real_sharpe is NaN")
    null_sharpes = np.asarray(null_sharpes, dtype=float)
    valid = null_sharpes[~np.isnan(null_sharpes)]
    n_dropped = len(null_sharpes) - len(valid)
    if len(valid) == 0:
        raise ValueError("no valid null Sharpes to compare against")
    count = (valid >= real_sharpe).sum()
    p_value = (count + 1) / (len(valid) + 1)
    return p_value, n_dropped


def bonferroni_adjust(p: float, k: int) -> float:
    """Adjust a p-value for k tests viewed in a session.

    Returns min(1.0, p * k). Raises ValueError on invalid inputs.
    """
    if np.isnan(p) or p < 0 or p > 1:
        raise ValueError("p must be a real probability between 0 and 1")

    if k < 1:
        raise ValueError("k must be a positive integer")

    return min(1.0, p * k)


# ---------------------------------------------------------------------------
# Research workbench, part A: completed by Michael (AI_USAGE.md records who
# did which part). WORKBENCH_TODO.md explains what each one must do and why.
# The experiment runner (quantlab.backtest.workbench) calls both.
# ---------------------------------------------------------------------------
def count_hypotheses(runs: pd.DataFrame) -> int:
    """``runs`` has one row per logged run, with (among others) the columns
    ``factor``, ``factor_params``, ``start``, ``end``, ``delisting_return``
    and ``mode``. Two rows are the same hypothesis when factor,
    factor_params, start, end and delisting_return all match (two blanks
    match each other), so a quick run and a full run of the same config
    count once.
    """
    columns = ["factor", "factor_params", "start", "end", "delisting_return"]
    unique = runs.drop_duplicates(subset=columns)
    return len(unique)


def min_shuffles_to_pass(k: int, alpha: float = 0.05) -> int:
    """Smallest shuffle count where a Bonferroni-adjusted p can be below alpha.

    The best p-value n shuffles can produce is 1 / (n + 1) (see
    permutation_pvalue). After adjusting for k hypotheses that becomes
    k / (n + 1). Return the smallest n for which that is strictly below alpha.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if alpha <= 0 or alpha >= 1:
        raise ValueError("alpha must be between 0 and 1")
    # Exact for alpha = 0.05. Float rounding can be off by one for some
    # values of alpha.
    return int(k / alpha)


# ---------------------------------------------------------------------------
# Research workbench, part D (checkpoint workbench-cp2): completed by Michael
# (AI_USAGE.md records who did which part). WORKBENCH_TODO.md explains why the
# bare minimum is not enough. The experiment runner calls this for full runs.
# ---------------------------------------------------------------------------
def shuffles_for_full_run(k: int) -> int:
    """How many shuffles a full run does when the ledger holds k hypotheses.

    The rule: 10 times the minimum needed to pass at k, and never below
    2,000. k includes the run about to start. Returns an int.
    """
    needed = min_shuffles_to_pass(k)
    return max(needed * 10, 2000)
