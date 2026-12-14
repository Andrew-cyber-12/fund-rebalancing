# Post-report replication audit
13 December 2026. This supplements PLAN.md. It does not revise it.

The review first reconstructed the planned estimators directly from simulated prices for the original seeds.
An extra diagnostic batch of 160 matched seeds 30000 through 30159 produced a positive
drawdown slope, unlike the planned estimate. This batch was viewed before the following check.
It is labelled probe and excluded from the new summary.

To quantify stability, evaluate 10 consecutive disjoint batches of 160 seeds from 40000 through 41599.
Use all five schedules and frozen baseline parameters for all 1,600 blocks. Report all ten batches,
the mean H1 change (pp), H2 fraction of positive non-tied changes, phase-centred ACF change,
H3 per-seed OLS slope and the endpoint difference. Use two-sided 95% pointwise t intervals
for means and exact binomial intervals for sign shares. No further significance or selection rule.
The review is exploratory. Never pool the original block or the probe into the follow-up.

---

*Zhilin Andrew used ChatGPT for formatting, editing and drafting parts of the text.*
