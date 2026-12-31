# Limitations

## Data
- **Survivorship bias.** The 148-stock list was chosen in 2026, so it includes future winners (TSLA, META) and excludes companies that failed (Lehman, Bear Stearns). Results for 2005–2009 are the least reliable. EA was dropped mid-project after being delisted, a live example of the problem.
- **Universe grows over time.** Late IPOs (META 2012, ABBV 2013, etc.) mean 126 names in 2005 vs 148 by 2016.
- **The backtester can close dead stocks, but the data has none.** Since workbench-cp3 the engine settles a position when a stock stops trading. Every real-data result so far still uses the survivors-only list, so none of them has changed or become fairer.
- **Price factors only.** Free fundamental data only goes back to about 2025, so value, quality and growth factors can't be tested.
- **Data errors.** DHR shows a false +61% jump on 2016-07-05 (Fortive spin-off, mis-adjusted by Yahoo). Yahoo also occasionally returns unadjusted prices; the dataset was verified against independent downloads, but future downloads could be affected.

## Method
- **Significance tested before costs.** The p-value uses zero-cost backtests, because shuffled portfolios trade about twice as much as real ones and would be unfairly penalized. Costs are tested separately at 1x/2x/3x.
- **Shuffle method.** Stocks are reshuffled every rebalance. A "hold" shuffle that keeps random picks fixed could produce a wider null. We checked this and found no difference at 100 shuffles, but that sample can't rule out a small effect.
- **A delisting return is an assumption.** The engine applies whatever return the caller gives and refuses to guess one, but it cannot check it. The cash arrives on the first bar after the last trade date; real payouts, especially in a bankruptcy, can take much longer.
- **The main delisting assumption decides the verdict.** When the outcome of a delisted stock is unknown, the experiment names one assumed return before it runs, and only that one gets a verdict. Side checks show how much the answer depends on it, but they use 200 shuffles and can never confirm anything.
- **A stock that dies on the last day of a test is not settled.** Settlement happens on the first bar after the last trade, and here there is none. If the stock is still held, it stays at its last price, so a bankruptcy on that day costs nothing in the result (and a short in it earns nothing). The numbers are left that way. The engine counts these stocks (`n_held_delisted_at_end`) and the experiment report prints a warning.
- **A stock can still be picked on its last trading day.** Some factors keep giving a score after a stock's prices end: on made-up prices, momentum for 21 more bars (it skips the latest month), pca_reversal for a few, and ewma_vol until the end of the data. Since workbench-cp4, `drop_dead_scores` removes those scores, so a stock with no close price that day is not picked. It keeps its score on its last trading day, because removing it would use knowledge of the future. If it is picked that day, the order cannot fill and that slice of the portfolio stays in cash. This affects the real and the shuffled backtests alike, and only matters once the data contains delisted stocks. On the current price cache the rule removes no score from any of the 11 factors.
- **A settlement counts as turnover.** Turnover is measured from changes in weights, so a settled position adds to it even though nothing was traded. No cost is charged for it.
- **Bonferroni is conservative.** It assumes tests are independent, but periods overlap (2005–2024 contains the other four), so the adjustment is stricter than necessary.
- **Minimum p-value.** With 2,000 shuffles, p can't go below about 0.0005.
- **Not every borderline config was rerun.** market_beta 2005_2024 sits near a verdict cutoff at higher k (2 to 5) and was not rerun at 20,000 shuffles (about 11 hours), so its verdict uses 2,000 shuffles.

## Research ledger
- **The ledger undercounts k.** The experiment ledger (`results/experiments/`) records every run made through `scripts/run_experiment.py`, plus the 55 permutation results imported from before it existed. But research done before the ledger existed was not all recorded: the notebook experiments, the earlier factor and parameter choices, the first (cost-biased) version of the shuffle test and the one-off "hold" shuffle check left no entries. The true number of hypotheses tried is higher than the k the ledger reports, so Bonferroni-adjusted p-values computed from it are too optimistic by an unknown amount.
- **k counts configurations, not every choice.** Two runs are treated as the same hypothesis when the factor, its parameters, the dates and the main delisting assumption (`delisting_return`) match. Choices that are fixed in code rather than in the config (the universe, the 20% long/short split, monthly rebalancing, the normalization) are not part of that identity, so changing one of them and rerunning would not raise k. The logged git commit is the only record of such a change.
- **A verdict in the ledger table is only as good as today's k.** `scripts/show_ledger.py` works out the adjusted p and verdict each time it prints, so a run that shows PASS today can stop passing after more hypotheses are logged. Older 2,000-shuffle runs cannot pass at all once k is above 100; from then on the table shows them as "too few shuffles".
- **Repeating a full run is allowed.** The runner says so when a full run of the same hypothesis is already logged, but it does not stop you. A repeat does not raise k, so running one again until it passes would not be paid for.
- **The 20,000-shuffle reruns are not in the ledger.** They retested configurations that are already counted.

- **Open question: old factors on a new universe.** Undecided: does testing an already-tested factor again on a universe with delisted stocks count as a new hypothesis? Today it would not raise k unless the run also has a `delisting_return`. The ledger logs how many delisted stocks a run had, so either answer can be applied later.

## App
- **Counter resets on page refresh.** A user could avoid the multiple-testing penalty by refreshing.
- **Cost model is simplified.** Commission, spread and market impact are modeled, but not borrow costs for short positions.