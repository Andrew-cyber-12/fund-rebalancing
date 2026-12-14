# Code sources and technical notes

The README groups files by topic. Run the scripts from the repository root.

The notes below preserve method citations and explanations outside the Python source. See [the bibliography](paper/references.json) for publication details.

## audit.py

Independent estimators from simulated price paths. See REVIEW_DESIGN.md and PLAN.md.
Run separately with python audit.py. No calibration or confirmatory files are written.

## docs/notebook.py

Generate and execute the review notebook with standard Python.
Run at the repository root with python -m docs.notebook

## run.py

Run the main experiment, statistical tests and sensitivity checks.

## src/__init__.py

Financial Mathematics calendar concentration experiment.

## src/experiment.py

Empirical split, calibration and paired experiments. Concepts adapted from FinMath seminars 10–12.

**facts**
Columns are distinct paths. Compute all stats after the warm-up.

## src/extension.py

Exploratory analysis.
GARCH: Bollerslev (1986), doi:10.1016/0304-4076(86)90063-1.
Variance targeting, Gaussian quasi-likelihood, zero conditional mean.

**fit_garch**
Estimate on training data only. Work in units of sample standard deviation.

**other_phase_rate**
Recover extreme-day counts before subtracting those on the reference phase. This preserves exact ties when comparing the other four phases across schedules.

**trace**
Auditable path. All 160 books can also be exported by the CLI.

## src/figures.py

The charts use data from the project's simulations.
Run `python -m src.figures` in the project root to generate Figures 1–4 locally in `paper/` from the saved tables.

## src/inference.py

Paired inference for the experiment in PLAN.md.

One observation is a whole seed block. See PLAN.md for estimands.
Methods and implementations:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
https://doi.org/10.1093/biomet/26.4.404  (Clopper and Pearson, 1934)
https://doi.org/10.1214/aos/1176344552  (Efron, 1979)
https://www.jstor.org/stable/4615733  (Holm, 1979)

**holm**
Step-down adjusted p-values, mapped back to the original hypotheses.

**_panel**
Check completeness before pairing. Sorting by seed fixes bootstrap order.

**slopes**
Per-seed OLS slopes with intercept, c measured as a share in [0, 1].

**_mean_interval**
Two-sided, pointwise percentile interval. A seed keeps its whole pair.

**sign_summary**
Exact directional sign test and two-sided Clopper-Pearson interval.

**_test**
All diagnostics use the original differences. No winsorising or deletions.

**_contrast**
Descriptive H1 comparisons in percentage points, including the placebo.

**analyze**
Write and return tests and sensitivity tables for the complete run grid.

'effect' is the primary estimand. H2 tests the proportion of positive
changes among non-ties. Its 'mean' also includes ties, in correlation units.
For the two mean tests, 'p_sign' checks a different estimand and is only
a diagnostic. Only the three planned tests enter the Holm family.

## src/market.py

Order-driven market. Concepts from course seminars 6, 11, 12, Black & Scholes (1973),
Kirman (1993), RiskMetrics (1996). No vendor implementation imported.
Quantities are shares of a normalized index tracker. Cash is in index currency.
A path is vectorized over independent worlds. Only exogenous tapes are reused.

**phase_counts**
Integer fund counts in the five weekdays, fixed total and frequency.

**bs**
European call and its stock hedge; r=q=0. Course lecture 6, Black-Scholes.

**tape**
Independent per-seed information sets. Synchronous Kirman-style transitions.
Each trader switches with probability eps + h * prior fraction on opposite side.
Starting with zero shares, its cumulative imitative trades equal b/40 times the change in its binary mood since initialization. Independent noise also contributes to holdings.

**simulate**
Return all prices in log relative units and signed order components.
Scenario-major, then seed. Sufficient statistics compress identical or
proportional inventories exactly. Full ledger audit is available for one path.

## tests/test_inference.py

Independent checks of the PLAN.md estimands on synthetic seed blocks.
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html
https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
https://doi.org/10.1093/biomet/26.4.404  (Clopper and Pearson)
https://www.jstor.org/stable/4615733  (Holm)

**fixture**
A complete grid with paired shocks, exact ties and a null placebo.

## tests/test_market.py

Accounting and design invariants.

## verify.py

Integrity checks for the frozen numerical release.

## Repository preparation

The [course data](data/README.md) supply the GSPC series for the calibration and the GARCH fit.
The original market equations, seeds, estimators and decision thresholds are unchanged.

## Additional checks and illustration

The tests in `tests/test_replication.py` check the replication tables. The script `src/overview.py` reads `results/means.csv` and calls `phase_counts` for the README figure.

---

*Zhilin Andrew co-wrote the code with ChatGPT, which suggested ideas and hypotheses and implemented some of the functions. It also helped with formatting, editing and drafting parts of the text.*
