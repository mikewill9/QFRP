# Research workbench: Michael's parts

**Nothing left to write.** Parts F and G (checkpoint workbench-cp4) are done. cp4 still needs to be pushed, reviewed and merged to master. Parts A to E are done and merged to master.

| Part | What | Where | Tests | Status |
|---|---|---|---|---|
| F | `drop_dead_scores` | `src/quantlab/backtest/pipeline.py` | `tests/test_drop_dead_scores.py` | done, add6b4e |
| G | a change to `count_hypotheses` | `src/quantlab/analytics/significance.py` | the last two tests in `tests/test_significance_workbench.py` | done, b16278a |

The xfail markers are gone. The sections below are the original instructions, kept as the record of what each part had to do and why. AI_USAGE.md records who did what.

---

## F. drop_dead_scores(scores, close) (done, add6b4e)

Where: `src/quantlab/backtest/pipeline.py`, at the `>>> MICHAEL` note. It is already called in the two places that need it (`run_experiment` and `scripts/run_permutations.py`), on the raw factor scores, before normalization. For now it hands the scores back unchanged.

**What it does.** You get two tables of the same shape, one row per date and one column per stock: the factor's scores and the close prices. Give back the scores, except that a stock with no close price on a date has no score (NaN) on that date. Every other score stays exactly as it was.

**Why it exists.** Some factors keep scoring a stock after it is gone, because they look at older prices. On made-up prices, momentum goes on for 21 more days (it skips the latest month), pca_reversal for 4, and ewma_vol until the end of the data. If a dead stock has one of the best scores, the portfolio picks it, the order cannot fill, and that slice of the money sits in cash. It also takes the place of a stock you could have bought.

**Worked example.** DEAD trades for the last time on January 4.

| date | DEAD close | DEAD score in | DEAD score out |
|---|---|---|---|
| Jan 3 | 50 | 0.5 | 0.5 |
| Jan 4 (last trading day) | 40 | 0.7 | **0.7** |
| Jan 5 | none | 0.9 | **none** |
| Jan 6 | none | 0.8 | **none** |

A second stock, LIVE, has a price every day, so none of its scores change. This is the example test.

**The likely mistake.** Writing 0 instead of "no score". Zero is a real score: the stock still gets ranked against the others and can still be picked. Missing means it is left out of the ranking.

**When it is written:** delete the `xfail` marker, add at least one short test of your own, and run `python -m pytest tests/test_drop_dead_scores.py tests/test_workbench_delistings.py tests/test_backtest_permutation.py`. No result you already have should change: on the real price cache the rule removes no score from any of the 11 factors (checked 2026-12-26).

**You should be able to answer.**
1. DEAD keeps its score on January 4 even though it never trades again. Why would removing that score be cheating?
2. Normalization turns each day's scores into "how far from that day's average". Why do the dead scores have to go before that step and not after it?

---

## G. count_hypotheses: a different delisting_return is a different hypothesis (done, b16278a)

Where: your own function in `src/quantlab/analytics/significance.py`. Claude Code has not touched it. The docstring lists what makes two runs the same, so update that too.

**What it does.** Today two runs are the same hypothesis when factor, factor_params, start and end all match. From now on `delisting_return` has to match as well. The ledger table has that column. It is blank for all 56 existing entries, because they assumed nothing.

**Why it exists.** When a stock dies and the data does not say what holders got, you have to assume something, and the assumption can decide the result. If you could try -30%, then -100%, then 0% and keep the best one while k stayed the same, that would be three tries for the price of one. So the rule is: name ONE main assumption before the run, and it counts once. Changing it later is a new hypothesis. Side checks are listed in advance, can never pass, and do not raise k.

Until this is written, `run_experiment` refuses every config that has a `delisting_return`, because k would be too low. It finds out by trying your function on five made-up rows, so the refusal ends by itself once the function is right.

**Worked example.** Same factor, parameters and dates in every row.

| run | delisting_return | mode | new hypothesis? |
|---|---|---|---|
| 1 | -0.3 | quick | yes, the first |
| 2 | -1.0 | full | yes, a different assumption |
| 3 | -0.3 | full | no, same as run 1 |

Expected: **2**. This is the example test.

**The likely mistake.** Forgetting the blanks. Two runs that are both blank made the same (empty) assumption, so they match each other, and a blank never matches a number. Two checks: `python scripts/show_ledger.py` must still say k = 56, and your older tests must still pass. Look at the columns in the tables those tests build before you decide how to handle them.

**When it is written:** delete the `xfail` marker, add at least one short test of your own (blanks are a good subject), and run `python -m pytest tests/test_significance_workbench.py tests/test_workbench_delistings.py tests/test_backtest_workbench.py`.

**You should be able to answer.**
1. A run has a main assumption of -0.3 and side checks at -1.0 and 0.0. By how much does k go up, and why is that fair when three different results get printed?
2. The run at -0.3 does not pass, but its side check at 0.0 has a tiny p-value. You now run it again with 0.0 as the main assumption. What happens to k, and why is this second run weaker evidence than its p-value suggests?

---

# Workbench-cp3 and cp2: parts E and D (done)

Part E (checkpoint workbench-cp3) comes first, then part D (workbench-cp2), then parts A, B and C (workbench-cp1). The instructions are kept as the record of what each part had to do and why. AI_USAGE.md records who did what.

---

## E. settlement_cash(quantity, last_price, delisting_return) (done, e923374)

Where: the bottom of `src/quantlab/backtest/delisting.py`. The engine now uses it to close dead positions. The same commit added two short-position tests. The rest of this part is the original instructions.

**What it does.** A stock you hold has stopped trading for good. The engine is closing the position and asks one question: how much cash goes into the account? It gives you three numbers and wants one back (a `float`):

- `quantity`: how many shares you hold. Negative means you are short.
- `last_price`: the price the position was last valued at.
- `delisting_return`: what happened to the value after the last trade, as a fraction of the last price. 0.0 means holders were paid the last price, -1.0 means the shares became worthless.

The engine does the rest: it removes the position, adds your number to the cash, and writes the settlement in the ledger.

**Why it exists.** You cannot sell a stock that no longer trades, so a normal sell order never fills. Before this checkpoint the engine kept such a stock forever at its last price. A company could go bankrupt and the backtest would still count the shares at full value.

**Worked example (a long).** You hold 100 shares, the last price was $50, and the delisting return is -0.30.

| step | value |
|---|---|
| what the position was worth at the last price | 100 x $50 = $5,000 |
| what one share pays out: $50, less 30% of it | $35 |
| cash added to the account | 100 x $35 = **$3,500** |

This is the example test, in `tests/test_settlement_cash.py`.

**The short case is yours.** Pick your own numbers, and work out on paper what has to happen to the cash when you are short and the stock dies. Do it before you write any code, then turn it into a test. The example test only checks a long, so it cannot tell you whether shorts are right.

**The likely mistake.** Returning the profit or loss instead of the cash. In the example the position lost $1,500, but the answer is not -1,500. The position is about to disappear from the books, so the cash has to replace everything it was still worth.

**When it is written:** delete the `xfail` marker on the example test (it is strict, so the suite fails if you leave it there), add your short test, and run `python -m pytest tests/test_settlement_cash.py tests/test_backtest_delisting.py`.

**You should be able to answer.**
1. In the example, by how much does total equity (cash plus positions) change on the settlement day, and why is it not +$3,500?
2. `delisting_return` has no default, so you have to choose it every time. Suppose the code quietly used 0.0 whenever you forgot. Which kind of dead company would that get most wrong, and would a strategy that buys struggling stocks look better or worse than it really was?

---

## D. shuffles_for_full_run(k) (done, 81230b6)

Where: the last function in `src/quantlab/analytics/significance.py`. Full runs now use it to choose their shuffle count. The same commit added two more tests (k = 5 and the bad input k = 0).

**What it does.** It answers one question: how many shuffles should a full run do, now that k hypotheses have been tried? The rule, which came from Claude chat: 10 times the minimum needed to pass at that k, and never below 2,000. It takes k and returns a whole number (`int`). You already wrote the function that knows the minimum (A2).

**Why the bare minimum is not enough.** The minimum only makes a pass *possible*. At k = 56 it is 1,120 shuffles, and there a factor passes only if not one of the 1,120 shuffles beats it:

- no shuffle beats it: p = 1/1121, times 56 = 0.04996, just under 0.05
- one shuffle beats it: p = 2/1121, times 56 = 0.0999, not a pass

So one lucky shuffle decides everything. Take a factor that is really good: only 1 in every 2,000 random shuffles would beat it. Its adjusted p should be 56/2000 = 0.028, a pass. But with 1,120 shuffles, there is a 43% chance that at least one lucky shuffle turns up, and then it does not pass. With 11,200 shuffles up to 9 are allowed to beat it, about 6 are expected to, and it passes about 94% of the time. More shuffles do not make a bad factor look good. They make the answer depend less on the luck of the draw.

**Worked example.** k = 56, which is where the ledger is today.

| step | value |
|---|---|
| minimum needed to pass at k = 56 | 1,120 |
| 10 times that | 11,200 |
| is it below 2,000? | no, so the 2,000 rule changes nothing |
| answer | **11,200** |

This is the example test.

**The likely mistake.** Getting the "never below 2,000" part backwards, so that 2,000 becomes the most a run can do instead of the least. The two versions agree for some k and not for others, so check by hand at one small k and one large k. The example test covers the large side (k = 56) and your own test covers the small side (k = 5).

**You should be able to answer.**
1. At k = 1 your function and the bare minimum give very different numbers. What are they, and up to which k does the 2,000 rule decide the answer?
2. The number is fixed before the first shuffle runs. Suppose instead you looked at the p-value after 2,000 shuffles and added more only when it was just short of passing. Why would that make your passes worth less?

---

# Workbench-cp1: parts A, B and C (done)

Checkpoint: workbench-cp1. Part 1 (the runner, the ledger, the registry, parallel shuffles) was written by Claude Code. Part 2 below was Michael's, and it is finished: A, B and C are all done.

## Status

| Part | What | Commit |
|---|---|---|
| A1 | `count_hypotheses` and two more tests | 9653725 |
| A2 | `min_shuffles_to_pass` and two more tests | d4b341f |
| B | `FiftyTwoWeekHigh` (`__init__` and `compute`) and two more tests | 61e26fb |
| C | config `experiments/high_52w_2005_2024.toml` committed before the run | 8743192 (a0d03e6 removed duplicate keys, hypothesis unchanged) |
| C | quick screen run and logged in the ledger | 87afe0c |
| - | style cleanup with ruff, no behavior change | caaf4be |

No stub is left from cp1: there is no `NotImplementedError` body and no xfail test for any of these, and `scripts/show_ledger.py` prints k (56 after the first run).

Who wrote which part of each item (Michael, with skeletons and hints from Claude chat) is recorded in AI_USAGE.md. The result of the first run is in docs/research_roadmap.md section 4.

The sections below are the original instructions, kept as the record of what each item had to do and why. They are written as instructions because that is what they were; nothing in them is still pending.

---

## A1. count_hypotheses(runs) (done, 9653725)

**What it must do.** You are given the ledger as a table, one row per run. Return how many different hypotheses are in it, as a plain `int`. Two rows are the SAME hypothesis when all four of these match: `factor`, `factor_params`, `start`, `end`. Nothing else matters: not `mode`, not `name`, not the wording of the hypothesis text, not the p-value. An empty table has zero hypotheses.

`runs` is a pandas DataFrame. Its columns include `factor`, `factor_params`, `start`, `end`, `mode` (all text) plus others you can ignore. `factor_params` is the factor's settings written as text, for example `{"lookback": 5, "min_history": 6}`; treat it as an opaque string and just compare it.

**Why it exists.** k is the number the p-value gets multiplied by (your `bonferroni_adjust`). If you test 20 ideas, one of them will look good at p < 0.05 by luck alone, so every p-value has to pay for all 20. The runner calls this function on the whole ledger (plus the run about to start) to get k.

**What goes wrong without it, or with it wrong.**
- Count too low (say you forget that a new window is a new hypothesis): results look more significant than they are. This is the dangerous direction.
- Count too high (say you count the quick run and the full run of one idea as two): you punish yourself for being careful, and the sensible habit of screening before confirming becomes expensive.
- Why `factor_params` is part of the identity: rerunning "the same factor" with window 126 instead of 252 until something passes is the most common way people fool themselves. Same name, different settings, different hypothesis.

**Worked example by hand.**

| row | factor | factor_params | start | end | mode |
|---|---|---|---|---|---|
| 1 | momentum | `{"lookback": 252, ...}` | 2015-01-01 | 2019-12-31 | quick |
| 2 | momentum | `{"lookback": 252, ...}` | 2015-01-01 | 2019-12-31 | full |
| 3 | momentum | `{"lookback": 252, ...}` | 2020-01-01 | 2024-12-31 | full |
| 4 | st_reversal | `{"lookback": 5, ...}` | 2015-01-01 | 2019-12-31 | quick |

Rows 1 and 2 are one hypothesis (only the mode differs). Row 3 is a new one (different dates). Row 4 is a new one (different factor). Expected output: **3**. This is the example test.

**Tools to look up** (there are at least three reasonable ways; pick one and understand it):
- pandas: `DataFrame.drop_duplicates` and its `subset` argument
- pandas: `DataFrame.groupby` and the `ngroups` attribute
- plain Python: a `set` of tuples, with `zip` or `DataFrame.itertuples` to walk the rows

**Most likely mistakes.**
- Returning the number of rows. That is the number of runs, not hypotheses.
- Including `mode` (or `name`) in what you compare. Then quick + full counts twice.
- Returning a numpy integer or a float instead of an `int`. The runner checks the type and raises.
- Forgetting the empty ledger. Decide what an empty table gives and test it.

**Python reminders (Java/C habits).**
- Length is `len(x)`, not `x.length` or `x.size()`.
- A tuple like `("momentum", "2015-01-01")` can go straight into a `set` or be a `dict` key. You do not need to write a class with `equals` and `hashCode`.
- `==` on two strings compares their contents (in Java it compares references).
- pandas methods return a NEW table and leave the original alone, like Java `String` methods. If you ignore the return value, nothing happened.

**You should be able to answer.**
1. Why do a quick run and a full run of the same config count once, and why is that fair rather than a loophole?
2. You change `high_52w` from a 252-bar window to 126 bars and run it again under the same name. Does k go up? Should it?
3. LIMITATIONS.md says the ledger undercounts k. Which direction does that push your verdicts, and what could you do about it?

**Tests you write (at least two, hand-computed).** Ideas, not answers: an empty ledger; a ledger where only `factor_params` differs between two rows; a ledger with the same row five times.

---

## A2. min_shuffles_to_pass(k, alpha=0.05) (done, d4b341f)

**What it must do.** Return the smallest number of shuffles n at which a result could still pass after the Bonferroni adjustment for k hypotheses. In your own `permutation_pvalue`, the best p-value that n shuffles can ever produce is 1 / (n + 1), which happens when no shuffle beats the real Sharpe. After adjusting for k hypotheses that best case becomes k / (n + 1). You need the smallest whole number n where k / (n + 1) is STRICTLY below alpha. Return an `int`. Reject bad inputs with `ValueError`, the same way `bonferroni_adjust` does (k below 1; alpha not strictly between 0 and 1).

**Why it exists.** A shuffle test has a floor: with 200 shuffles the smallest possible p is 1/201 = 0.005. Multiply that by k = 56 and you get 0.28. So at k = 56 a 200-shuffle run cannot pass no matter how good the factor is. The runner calls this function before starting and warns you when the shuffle count you asked for can never reach significance.

**What goes wrong without it.** You wait for a full run, it prints FAIL, and you conclude the factor is weak, when in fact a pass was arithmetically impossible. A test that cannot pass tells you nothing. This is also why the ledger eventually forces more shuffles: the more hypotheses you have tried, the more shuffles each new one needs.

**Worked example by hand.** k = 1, alpha = 0.05. Try values of n:

| n | best p = 1 / (n + 1) | strictly below 0.05? |
|---|---|---|
| 18 | 1/19 = 0.0526 | no |
| 19 | 1/20 = 0.0500 | no (equal is not below) |
| 20 | 1/21 = 0.0476 | yes |

Expected output: **20**. This is the example test. Before you write any code, do the same table by hand for k = 3 and write down your answer; it becomes one of your own tests.

**Tools to look up.**
- Python's `math` module: `math.floor`, `math.ceil`
- integer division `//` versus true division `/`
- `fractions.Fraction`, if you want exact arithmetic with no rounding at all
- or no library at all: a `while` loop that tries n = 1, 2, 3, ... is a perfectly good first version, and a good way to check a formula afterwards

**Most likely mistakes.**
- Off by one. There are two places to slip: the "+ 1" in (n + 1), and "strictly below" versus "at most". Your k = 1 table catches both: 19 is wrong and 21 is wrong.
- Float rounding. 0.05 cannot be stored exactly in binary, so a division by alpha can land a hair above or below a whole number, and then rounding up or down moves your answer by one. Whatever formula you use, check it against the slow loop for many values of k.
- Returning a float (20.0) instead of an int (20).

**Python reminders (Java/C habits).**
- `/` ALWAYS gives a float in Python: `7 / 2` is `3.5`, and `20 / 1` is `20.0`. Integer division is `//`. In Java and C, `7 / 2` is 3; here it is not.
- Python ints never overflow, so you do not need `long`.
- There is no `++`. Write `n += 1`.
- `and`, `or`, `not` instead of `&&`, `||`, `!`.
- Errors: `raise ValueError("message")`, not `throw new ...`.
- `True` and `False` are ints in Python (`True == 1`). Decide whether `min_shuffles_to_pass(True)` should be accepted.

**You should be able to answer.**
1. Where does the "+ 1" come from, and what would be wrong with a p-value of exactly zero?
2. At what k does a 2,000-shuffle full run become unable to pass? Work it out by hand, then check with your function.
3. If k doubles, what happens to the number of shuffles needed? What does that say about the cost of testing many ideas?

**Tests you write (at least two, hand-computed).** Ideas: your k = 3 table; a bad input that must raise; the k from question 2 and the k one above it.

---

## B. One factor of your own: research/factors/high_52w.py (done, 61e26fb)

Default suggestion: 52-week-high proximity. You may pick a different idea; if you do, rename the file and the class, change the name inside `register_factor(...)` at the bottom of the file, and change the import line in `src/quantlab/research/factors/__init__.py`.

**What it must do.** For every stock and every day t:

    score = close on day t  /  highest close over the trailing `window` bars

A bar is one trading day; 252 bars is about one year. My example test assumes the window ENDS at day t and INCLUDES day t, so the score can never be above 1. A stock at its one-year high scores exactly 1.0; one that is 30% below it scores 0.7. Higher score = more attractive (the rule every Factor follows), so this factor bets that stocks near their highs keep doing well.

Two methods to write:
- `__init__(self, window=252)`: remember the window, reject a window that makes no sense (the other factors raise `DataError`), and set `self.min_history` to the number of bars needed before the first real score exists. Read `Momentum.__init__` in momentum.py to see the pattern.
- `compute(self, dataset)`: return a table with the same dates (rows) and the same stocks (columns) as `dataset.close`. Days that do not yet have a full window behind them must be NaN.

The last line of the file (`register_factor("high_52w", ...)`) is already written. It is what lets a config say `factor = "high_52w"`.

**Why it exists.** It is your first hypothesis that is not one of the 11 already tested, and it is the first factor to go through the ledger from the start: hypothesis written first, quick screen, then one full run, all counted.

**What goes wrong if it is wrong.** The two classic factor bugs both make a backtest look BETTER than reality, which is why they survive: nobody goes looking for a bug in a good result.

**Worked example by hand.** One stock, window = 3 (so you can do it on paper), closes on five days:

| day | close | the 3 closes in the window | highest | score |
|---|---|---|---|---|
| 0 | 10 | only 1 bar so far | - | NaN |
| 1 | 12 | only 2 bars so far | - | NaN |
| 2 | 11 | 10, 12, 11 | 12 | 11/12 = 0.9167 |
| 3 | 9 | 12, 11, 9 | 12 | 9/12 = 0.75 |
| 4 | 12 | 11, 9, 12 | 12 | 12/12 = 1.0 |

This is the example test (it also has a second stock that only ever rises, which scores 1.0 on every valid day).

**Tools to look up.**
- pandas: `DataFrame.rolling`, especially what its `min_periods` argument does and what its default is
- pandas: the `.max()` of a rolling window
- pandas: dividing one DataFrame by another (it lines up rows and columns for you)
- this project: `dataset.close`, and the helper the base class gives you for checking that the dataset is long enough (see the first line of `Momentum.compute`)

**Most likely mistakes.**
- **Lookahead bias.** The score on day t may use prices up to and including day t and NOTHING later. Three ways to break that by accident: taking the highest close of the whole column (that includes the future); a window that is centered on day t instead of ending at it; shifting data backwards in time. A lookahead factor produces a beautiful backtest that is impossible to trade. The check: change some prices AFTER day t and confirm every score up to day t is exactly unchanged. `tests/test_research_factors.py::test_momentum_skip_excludes_recent_window` and `tests/test_data_universe.py` show the pattern.
- **Warm-up NaN rows.** The first rows do not have a full window. They must be NaN, not a score computed from a shorter window. A "highest close of the last year" computed from three days of data is a different, noisier factor, and quietly filling those rows in hides the problem instead of fixing it. Look hard at `min_periods`.
- **`min_history` wrong or not set.** The runner uses it to refuse a test window that starts before the factor has warmed up. If you leave it at the default of 1, that protection is switched off and the first months of a backtest silently have no scores.
- **Using `dataset.high` instead of `dataset.close`.** Either can be defended, but they are different factors. The example test uses closes.
- **Forgetting `return`.** See below.

**Python reminders (Java/C habits).**
- `self` is not automatic. Every method takes `self` as its first parameter, and every attribute is `self.window`, never bare `window`.
- `__init__` is the constructor. You create an object with `FiftyTwoWeekHigh(window=252)`; there is no `new`.
- You do not declare fields. Assigning `self.window = window` inside `__init__` creates it.
- A function that reaches the end without `return` returns `None`, with no compiler error. If `compute` gives you `None`, you forgot `return`.
- Indentation is the braces. A line indented one level too little is outside the method.
- Do not write nested `for` loops over days and stocks. pandas works on the whole table at once; a loop version would be hundreds of times slower and easier to get wrong.

**You should be able to answer.**
1. On day t, what is the most recent price your score uses? How does your own test prove it?
2. Why are the first rows NaN, exactly how many are there for window = 252, and what would go wrong if you filled them in?
3. What does a score of 0.7 mean in words? Can a score be above 1? Below 0?

**Tests you write (at least two, hand-computed).** One of them should be the lookahead test described above. Other ideas: a stock that falls every day (work out its scores by hand); a window that is not allowed (what should happen?); what `min_history` should equal.

---

## C. Your first experiment config (done, 8743192 and 87afe0c)

**What was run.** `experiments/high_52w_2005_2024.toml`, `mode = "quick"`, once. Gross Sharpe -0.53, raw p 0.99, k = 56. The screen did not beat the shuffles and no full run was made. The write-up is in docs/research_roadmap.md section 4.

**What to do.** Copy `experiments/TEMPLATE.toml` to a new file in `experiments/`, fill in every field, and COMMIT THE CONFIG BEFORE YOU RUN IT. Then run:

    QUANTLAB_CACHE_DIR=~/.quantlab/cache_2004_2024 python scripts/run_experiment.py experiments/<your file>.toml

**The hypothesis sentence is the part that matters.** Write what you expect to see and why, before you have seen anything. A good one names a direction and a reason and could turn out to be wrong, for example the shape "Stocks near X should outperform because Y, so I expect a positive gross Sharpe that beats the shuffles." A bad one is "see if it works": it cannot be wrong, so it cannot be right either.

**Why commit first.** The commit timestamp proves the prediction came before the result. It also keeps the run's "dirty" flag clean: the runner records whether there were uncommitted changes, and an uncommitted config counts.

**Suggested sequence.** `mode = "quick"` first. It prints `SCREEN ONLY, cannot confirm`. If the screen looks hopeless, stop there; that is a real result and it is in the ledger. If it looks interesting, change `mode` to `"full"`, commit, and run once. The quick and full runs of one config count as one hypothesis (that is your A1).

**Things to decide before running, not after.** Which period, and why that one. Whether you will run other periods (each one is another hypothesis and raises k). What result would make you drop the idea.

**After the run.** `python scripts/show_ledger.py --hypothesis` shows it in the table. Commit the new folder under `results/experiments/` so the ledger follows you to the other machine.

---

## Finishing checklist for cp1 (all done)
- `python3 -m pytest` is fully green with no xfail, and no stub marker is left in any `.py` file.
- AI_USAGE.md records the three Part 2 items with their commit hashes. They are listed in their own section rather than under "Hand-written (Michael)", because Claude chat supplied skeletons and hints and the disclosure says so item by item.
- The commits are tagged in their messages (see the Status table at the top).

## Decisions I made (Claude Code), for you to overrule
- **Where the shared shuffle code lives:** `src/quantlab/backtest/permutation.py`. It imports `backtest.pipeline` and `backtest.strategy`, and the architecture rule says `analytics` may depend only on core, so it could not go next to your functions in `analytics/significance.py`.
- **`PERIODS` moved into the package too** (same file). The script re-exports it, so `app/api.py`, which reads it off the script, is untouched.
- **What makes two runs the same hypothesis:** factor + factor_params + start + end. I added factor_params because a re-tuned window under the same name is a new hypothesis. You own this definition now; if you change it, change the docstring and the example test with it.
- **k includes the run about to start.** The runner passes your function the completed ledger plus one row for the current run.
- **Failed runs are kept but not counted.** A run that crashes is logged with status "failed"; it is left out of the table passed to `count_hypotheses` because it never produced a p-value. `show_ledger.py --all` shows them.
- **Quick and full use different random shuffles.** A full run uses exactly the same seeds as `run_permutations.py` (so a full run of a shipped config reproduces its shipped p-value, which I verified; since cp2 a full run is longer, so its first 2,000 shuffles match instead). A quick run draws from a separate stream, so the full run is checked against shuffles the screen never saw.
- **Full-run verdict bands are the app's:** adjusted p below 0.05 is PASS, above 0.20 is FAIL, in between INCONCLUSIVE. A test keeps the two sets of numbers equal.
- **Registering a factor does not add it to `PRICE_FACTOR_BUILDERS`.** That dict still has exactly the same 11 entries, so the app menu and the 55-config grid are unchanged. `quantlab.backtest.pipeline` registers those 11 under their existing names.
- **A factor is registered with a builder that fixes its parameters** (`lambda: FiftyTwoWeekHigh(window=252)`), the same style as `PRICE_FACTOR_BUILDERS`. One name, one exact configuration.
- **The runner refuses a window the factor has not warmed up for** (uses `min_history`), and a window that runs past the available prices, instead of quietly testing a shorter period.
- **The dirty-tree check ignores `results/experiments/`**, because logging a run adds files there and every later run would otherwise be flagged dirty.
- **Imported history:** the 50 shipped results plus the 5 machine-local roll_spread files, 55 entries, each marked `source = import` with its original commit, timestamp and runtime, and the hypothesis recorded as "(not recorded: run before the ledger existed)". The 14 runs of the 20,000-shuffle rerun are not imported: they retest configs already counted.
- **`run_permutations.py` gained one behaviour:** when it has a single config to run it spreads that config's shuffles over `--workers` processes. Several configs still run one process per config with serial shuffles, as before.
- **Not done in cp1, on purpose (cp2 replaced the fixed 2,000, see part D):** no `n_shuffles` override in the config. Full is fixed at 2,000, which stops being enough to pass once k gets large enough (A2 question 2 asks you for the exact number). When the warning starts firing, that is the time to add a higher-precision mode.
