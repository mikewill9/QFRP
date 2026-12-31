# AI Usage

## How we used AI

Michael Williams:
Michael wrote the core statistical functions by hand: the within-date shuffle, the permutation p-value, and the Bonferroni adjustment, plus their tests. Claude Code wrote larger infrastructure: the backtest pipeline module, the permutation runner, and the API layer. Michael directed each task, reviewed every change before committing, and rejected or corrected approaches when needed (for example, catching that the original shuffle test was biased by trading costs). Michael also used Claude in chat for design review, research on significance thresholds, and code skeletons he completed himself.

## Hand-written (Michael)

- permute_within_date + tests
- permutation_pvalue + tests
- bonferroni_adjust + tests
- get_batch_analysis in app/api.py (commit 34442a5)
- Claim content in app/claims.py: every claim, mapping, match level and description (commit 1e82755)

## AI-assisted (Claude Code, reviewed by Michael)

- Backtest pipeline extraction (pipeline.py)
- Permutation runner (run_permutations.py)
- Data extension to 2005, EA removal
- app/api.py, including reversed-verdict logic and roll_spread exclusion
- CONTRACT.md
- Shipping precomputed results
- High-precision rerun tooling: --config flag in run_permutations.py, compare_permutations.py, tests/test_run_permutations_cli.py
- PROJECT_HANDOFF.md update (post-Checkpoint 11 section)
- Pre-submission documentation cleanup and the README libraries list
- Fluke v3 scaffold (branch fluke-v3, the first commit after f7d3aa9 / origin/bp-frontend): component and page skeletons, routing, URL state, CSS, the /api/batch and /api/claims HTTP routes, structural tests and xfail test specs. The statistical function get_batch_analysis, claim mappings and descriptions (app/claims.py), and user-facing sentences were initially left as marked stubs. Michael subsequently implemented get_batch_analysis and wrote the claim content by hand (see Hand-written above). The frontend wording was later AI-drafted and applied with ChatGPT/Codex as documented below. See SCAFFOLD_TODO.md.
- app/claims.py: fixed typos and wording only; the survivorship sentence and all other claim text are Michael's
- User-test fixes (frontend): disabled Plotly zoom/pan, reworded the "related" claim badge and notice, added the "real or luck" intro sentence, and added MetricHelp to the reveal step's p-value labels (the new wording was supplied in the task, not written by Claude Code; see "Drafted with Claude (chat), edited by us" below)
- Pre-submission security check: scanned the repo and git history for secrets and personal info, audited npm and Python dependencies, and tested CORS and error responses; added the live link and a local-run line to README.md. Follow-up fixes from that check: .env and .claude/ added to .gitignore, zod updated with npm audit fix, extra quotes removed from 404 error messages in app/ui/server.py (with a test), and stale notes updated in README.md, IMPLEMENTATION_STATUS.md and two test docstrings

- Research workbench v1, Part 1 (branch workbench-cp1): moving the shuffle code (rebalance_dates, shuffle_zscores, config_entropy, the cache check, PERIODS) from run_permutations.py into src/quantlab/backtest/permutation.py; parallel shuffles inside one config (null_distribution); the experiment runner (src/quantlab/backtest/workbench.py, scripts/run_experiment.py); the experiment ledger, the import of the 55 earlier permutation results into it, and scripts/show_ledger.py and scripts/import_permutation_history.py; the factor registry (src/quantlab/research/factors/registry.py); experiments/TEMPLATE.toml; WORKBENCH_TODO.md; and their tests (tests/test_backtest_permutation.py, tests/test_backtest_workbench.py, tests/test_research_registry.py). Claude Code also wrote the stubs, docstrings and one example test each for the Part 2 items below (tests/test_significance_workbench.py, tests/test_factor_high_52w.py).

- Research workbench v1, wrap-up (branch workbench-cp1): added match= to the two pytest.raises(ValueError) calls in tests/test_significance_workbench.py so ruff PT011 passes (the inputs and the expected error type are unchanged); and the wrap-up edits to WORKBENCH_TODO.md, docs/research_roadmap.md, docs/architecture.md, PROJECT_HANDOFF.md and the Part 2 section below, written by Claude Code from Michael's notes; and stale comments and docstrings (the "stubs", "Michael writes this" and xfail wording) updated in src/quantlab/analytics/significance.py, src/quantlab/research/factors/high_52w.py, tests/test_significance_workbench.py, tests/test_factor_high_52w.py and CLAUDE.md, with no code changes.

- Research workbench checkpoint workbench-cp2, Part 1 (branch workbench-cp2): the full-run shuffle count taken from shuffles_for_full_run(k) and fixed before the run starts, the message when a full run is already logged, the "full" label for imported runs above 2,000 shuffles, and the adjusted p and verdict columns at today's k (src/quantlab/backtest/workbench.py, scripts/run_experiment.py, scripts/show_ledger.py, experiments/TEMPLATE.toml); removal of the old "not written yet" fallbacks; their tests (tests/test_backtest_workbench.py); and the doc updates. Claude Code also wrote the stub, docstring, example test and WORKBENCH_TODO.md part D for shuffles_for_full_run, but not its body. The "10 times the minimum, never below 2,000" rule came from Claude chat (see the cp2 Part 2 section below).

- Research workbench cp2, wrap-up (branch workbench-cp2): the edits that mark shuffles_for_full_run as written, in the docs and in comments and docstrings (src/quantlab/analytics/significance.py, src/quantlab/backtest/workbench.py, tests/test_significance_workbench.py, tests/test_backtest_workbench.py), written by Claude Code from Michael's notes. No function body or test value changed.

- Research workbench checkpoint workbench-cp3, Part 1 (branch workbench-cp3): stocks that stop trading. Claude Code wrote the Delisting class (src/quantlab/backtest/delisting.py), the settlement step, order cancelling and the "prices end with no entry" error in the engine, the settlement records in the portfolio, ledger and result, the delistings argument through run_ls_backtest and the shuffle test, with a matching one-word change to a stand-in function in tests/test_backtest_workbench.py (engine.py, portfolio.py, events.py, results.py, pipeline.py, permutation.py), their tests (tests/test_backtest_delisting.py), and the doc updates. Claude Code also wrote the stub, docstring, one example test (tests/test_settlement_cash.py) and WORKBENCH_TODO.md part E for settlement_cash, but not its body (see the cp3 Part 2 section below). The specification was drafted by Claude chat.

- Research workbench cp3, wrap-up (branch workbench-cp3): the edits that mark settlement_cash as written and list the open items, in the docs and in one comment in src/quantlab/backtest/delisting.py, written by Claude Code from Michael's notes. No function body or test changed.

- Research workbench checkpoint workbench-cp4, Part 1 (branch workbench-cp4): making the experiment runner ready for delisted stocks. Claude Code wrote the delisting_return and delisting_side_checks config fields, the DelistedStock class, passing delistings through run_experiment, the side checks, the delisting_return ledger column, the refusal while count_hypotheses does not know about delisting_return, and the report lines (src/quantlab/backtest/workbench.py, delisting.py); the count of stocks held at the end that last traded on the final bar (engine.py); their tests (tests/test_workbench_delistings.py, and additions to tests/test_backtest_delisting.py, tests/test_backtest_permutation.py and tests/test_backtest_workbench.py), including an engine test with hand-computed final equity that uses Michael's settlement_cash; and the doc updates. For Part 2, Claude Code wrote the drop_dead_scores stub, its docstring and the two calls to it, one example test each for drop_dead_scores and the count_hypotheses change (tests/test_drop_dead_scores.py, tests/test_significance_workbench.py), and WORKBENCH_TODO.md parts F and G. It did not write the body of drop_dead_scores and did not edit count_hypotheses. The specification was drafted by Claude chat. The rule (one main delisting assumption per experiment, side checks that never pass, k goes up when the main assumption changes) was proposed by Claude chat after Michael reasoned that k goes up when an assumption is not written down first, and Michael approved it.

- Research workbench cp4, wrap-up (branch workbench-cp4): the edits that mark drop_dead_scores and the count_hypotheses change as written, in the docs and in comments and docstrings (src/quantlab/backtest/pipeline.py, src/quantlab/backtest/workbench.py, tests/test_drop_dead_scores.py, tests/test_significance_workbench.py, tests/test_workbench_delistings.py), written by Claude Code from Michael's notes. No function body or test value changed.

## Research workbench cp4, Part 2: written by Michael, with skeletons and guidance from Claude chat

drop_dead_scores in src/quantlab/backtest/pipeline.py (part F, commit add6b4e) and the change to count_hypotheses in src/quantlab/analytics/significance.py (part G, commit b16278a).

- F, drop_dead_scores: Claude chat explained the True/False table and .where(), showed close.notna(), and gave a one-line skeleton with two blanks. Michael filled it in.
- F, halt test: the case and the skeleton came from Claude chat, the scores and expected values from Michael.
- G, count_hypotheses: Claude chat pointed to the line to change, and Michael wrote the new line. The docstring wording and the blank-column line added to two older tests came from Claude chat.
- G, blanks test: the case and the skeleton came from Claude chat, the values and expected count from Michael.
- Claude Code wrote the stub, the example tests and the instructions.

## Research workbench cp3, Part 2: written by Michael, with skeletons from Claude chat

settlement_cash in src/quantlab/backtest/delisting.py (commit e923374).

- Michael worked out the formula from percent-change examples, then wrote the function and two short-position tests.
- Claude chat provided the two-line skeleton, the test skeletons, and the cp3 specification.
- Claude Code provided the example test and the stub.

## Research workbench cp2, Part 2: written by Michael, with the rule, a skeleton and guidance from Claude chat

shuffles_for_full_run in src/quantlab/analytics/significance.py (commit 81230b6). Claude Code wrote the stub, the docstring and the k = 56 example test, not the body.

- The rule (10 times the minimum, floor of 2,000) came from Claude chat.
- Michael worked the k = 5 and k = 56 examples by hand, with corrections from Claude chat.
- The body: the two-line skeleton came from Claude chat and Michael filled it in.
- Two extra tests (the 2,000 floor at k = 5, and the bad input k = 0): Michael wrote both by adapting his own earlier tests, with guidance from Claude chat on what to change.

## Research workbench v1, Part 2: written by Michael, with skeletons and hints from Claude chat

Claude Code wrote the stubs, the docstrings and one example test per item (see Part 1 above). It did not write any of the bodies below. This is what happened for each item:

- count_hypotheses in src/quantlab/analytics/significance.py (commit 9653725): Claude chat gave a 3-line skeleton with blanks; Michael filled it in. Two extra tests: skeletons from Claude chat, values by Michael.
- min_shuffles_to_pass in the same file (commit d4b341f): Michael derived the formula int(k / alpha) by hand from worked tables, with hints from Claude chat. Input checks: skeleton from Claude chat, filled in by Michael. Claude chat found the float-rounding caveat. Two extra tests: skeletons from Claude chat, values by Michael.
- FiftyTwoWeekHigh in src/quantlab/research/factors/high_52w.py (commit 61e26fb): skeletons from Claude chat for __init__ and compute, blanks filled in by Michael. Lookahead test and falling-stock test: skeletons from Claude chat, numbers hand-computed by Michael.
- experiments/high_52w_2005_2024.toml (commit 8743192; a0d03e6 removed duplicate keys and left the hypothesis unchanged): hypothesis written by Michael. Claude chat reviewed it and suggested edits, including changing "negative" to "close to 0", which made the prediction less accurate (the gross Sharpe came out at -0.53).
- Factor choice: the default suggested in WORKBENCH_TODO.md (written by Claude Code); literature check by Claude chat.
- Style cleanup (commit caaf4be): ruff auto-fix, no behavior change.

## Drafted with Claude (chat), edited and approved by Michael

- Verdict text, reversed-verdict text, survivorship note
- LIMITATIONS.md
- Planning and teamwork messages and outlines
- docs/amihud_survivorship.md: outline and some wording drafted with Claude chat; data checks run, claims verified, and final text written by Michael
- Running app directions in README.md

## Drafted with Claude (chat), edited by us

- Video script (first draft written by Claude Code from our outline)
- CAC submission answers
- User-test fix wording (the "CLOSE, NOT EXACT" badge and notice, the "real or luck" intro sentence)

## Methodology decisions (made by Michael after reviewing options with Claude)

- Zero-cost significance test, Bonferroni correction, verdict cutoffs, dropping roll_spread, featuring the survivorship result
- Research workbench, checkpoints workbench-cp1 to workbench-cp4: the specifications (prompts) were drafted by Claude chat. Michael set the direction (a research platform for his own use), chose among the options, and approved each commit. The cp1 specification covered a required hypothesis, quick runs as a screen that can never pass, a committed ledger, and which parts are hand-written. Design choices Claude Code made inside it are listed for Michael's review at the end of WORKBENCH_TODO.md

Bhavik's Work Documentation

## How we used AI — Bhavik Patel

Bhavik used ChatGPT for initial frontend scaffolding, selected component
implementations, and troubleshooting. He substantially rewrote most of
the supplied styles.css, retaining AI-generated typography, colors, and
some formatting. He also worked out the unique-configuration tracking
and results-context implementation, and handled most of the React page
structure, routing, Git workflow, and Vercel CLI deployment, with
targeted AI guidance when issues arose.

## Written or substantially reworked by Bhavik

- Most of styles.css, rewritten from an AI-generated starting point.
- Unique-configuration tracking: loadViewedConfigs(), sessionStorage
  persistence, and tracking distinct factor-period combinations
  in runAnalysis().
- Passing n_configs_viewed to the backend for statistical adjustment.
- Results context: displaying permutation counts, dropped draws,
  turnover, names_per_year, and limitations.
- React page organization and navigation using App.jsx, BrowserRouter,
  NavLink, and Routes.

## AI-assisted implementation

- Initial AnalyzerPage.jsx scaffolding and API-connected results layout.
- Plotly chart setup: mapping equity_curve and cost_stress data into
  chart traces and configuring shared chart settings through
  baseChartLayout().
- Reversed-FAIL presentation: conditional verdictClass styling and
  displaying reverse p-values when verdict.reversed is true.
- Typography, color choices, and some visual formatting retained
  in styles.css.
- Missing-value fixes for null_turnover and n_dropped.
- vercel.json fallback routing for opening and refreshing /analyzer
  directly.

## AI-assisted troubleshooting and deployment

- Targeted help with Git push rejection and a research-notebook
  merge conflict.
- Explanation of the Vite bundle-size warning and guidance on build
  and lint checks.
- Render setup guidance, including Python-version pinning and
  frontend-origin configuration.
- Targeted Vercel CLI help with project creation, root-directory
  prompts, and environment variables.
- Debugging guidance for empty factor and period dropdowns using
  browser Network and Console information.

## Work performed by Bhavik

- Substantially rewrote most of styles.css from an AI-generated starting
  point, retaining AI-generated typography, colors, and some formatting.

- Implemented or reworked unique-configuration tracking in AnalyzerPage.jsx:
  - Used loadViewedConfigs() to read previously viewed configurations
    from sessionStorage.
  - Identified each configuration using a factorKey::periodKey string.
  - Used viewedConfigs.includes(comboKey) in runAnalysis() to avoid
    counting the same combination more than once.
  - Saved the updated list under qfrp-viewed-configs.
  - Sent nextViewed.length as n_configs_viewed to /api/analysis and
    /api/verdict, leaving statistical calculations to the backend.

- Implemented or reworked the results-context displays:
  - Displayed n_permutations, n_dropped, turnover, and null_turnover
    in the Test details section.
  - Used Object.entries(result.names_per_year) to render yearly counts.
  - Used result.limitations.map() to display the backend's limitations.
  - Applied AI-suggested missing-value handling for null_turnover
    and n_dropped.

- Organized the React page structure and navigation:
  - Used BrowserRouter in main.jsx.
  - Defined the Home and Analyzer routes in App.jsx through Routes
    and Route.
  - Used NavLink for the main navigation and Link for the Home page's
    Open the analyzer button.
  - Connected the shared stylesheet through the styles.css import
    in main.jsx.

- Integrated the frontend with the backend:
  - Connected factor and period selections to API requests.
  - Passed the selected factor, period, and configuration count
    through the analysis workflow.
  - Checked that returned data appeared in the corresponding
    frontend sections.

- Performed local verification:
  - Ran npm run build and npm run lint.
  - Checked the Home and Analyzer pages in the browser.
  - Reported errors and applied targeted fixes with AI assistance.

- Managed the Git workflow:
  - Committed and pushed frontend changes on bp-frontend.
  - Incorporated Michael's master changes into the frontend branch.
  - Used AI guidance to resolve the unintended conflict in
    notebooks/momentum_research.ipynb by retaining Michael's version.

- Configured and deployed the application:
  - Linked the frontend directory to the qfrp-frontend Vercel project.
  - Configured VITE_API_BASE_URL to point to the Render backend.
  - Deployed the frontend using npx vercel --prod.
  - Configured Render's PYTHON_VERSION and FRONTEND_ORIGIN settings.
  - Checked the deployed pages and reported the empty-dropdown issue
    for further troubleshooting.

## Fluke v3 guide implementation — October 21, 2026

At Bhavik's request, ChatGPT/Codex applied the AI-drafted replacement code
from `Fluke_Complete_Guide_With_Code(2).md` to the uploaded fluke-v3
project at commit 34442a5. This covered 13 frontend files and the evidence
label mapping in analysisHelpers.js, completing the 34 BP text tasks.
The UI wording in these changes is AI-drafted, not claimed as hand-written
by Bhavik. Human review of the wording is done (confirmed by Michael,
October 25, 2026), including Michael's review of the five statistical-copy
areas identified in SCAFFOLD_TODO.md.

Codex compared the replacements with the existing source, installed
dependencies in a separate test environment, and ran the frontend build,
lint, existing Python tests, and checks against all 50 stored results.
Michael's statistical calculations, precomputed data, and unfinished claim
definitions were preserved. Detailed verification and release blockers are
recorded in IMPLEMENTATION_STATUS.md.
