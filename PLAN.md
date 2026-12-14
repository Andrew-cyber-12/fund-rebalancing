# When Everyone Plays It Safe • analysis plan before simulation
13 December 2026. A local, prospective design record, not an external preregistration.
The question, the three predicted directions and solo format come from the project discussion.

**Question.** Does bunching risk reviews change left tails if *each* mandate trades only once per five sessions? Shared targets can align trades after a shock (Daníelsson, Shin & Zigrand, 2004; Llacay & Peffer, 2019). Aymanns & Farmer (2015) motivate delayed risk feedback. Staggering could also prolong selling; the direction is falsifiable. Competing explanation for H2: a five-day deterministic calendar.

**Universe and design.** 160 agents including 40 target-volatility mandates. Five phase sizes [8+4j,8-j,8-j,8-j,8-j], j=0..8 in steps of 2. Thus peak share c = .2,.4,.6,.8,1. Rotate the common day by seed. Settle one net order per day against residual liquidity. Fund target is capped inverse EWMA volatility, independent of c; baseline impact of one aggregate fund reference position a=.12 in log price. Daily return and random shocks are not functions of c except via orders. Discard 500 days, keep 2000, record 160 independent paired seed blocks 10000..10159. Within a block share exogenous draws and calendar origin across conditions. No pooling days as independent observations. One blind mechanical calibration on disjoint seeds 2000..2039, dispersed c=.2, training volatility only. Use log changes of the provided GSPC series dated 2007–2011 for annual volatility and fixed 1% downside quantile (linear interpolation), 2012 onward reserved for diagnostics. No simulation results seen when fixing this design. Programme diagnostics may use separate seeds. No selection by p-values.

**One-sided hypotheses, family alpha .05**. Ties in sign test excluded. Report raw and Holm adjusted p across the three, plus pointwise two-sided 95% intervals from resampling independent seed blocks (20,000 draws for means). 
1. Principal: higher incidence of extreme daily log losses. Y is percent of kept days with r < train q01. D = Y(1) - Y(.2), in percentage points. H0 E[D] <= 0, H1 > 0. Paired t on seed differences, report mean and interval. A large common cut could overcome liquidity. 
2. Stronger volatility clustering: A = Pearson correlation of |r| at lag 5, D = A(1) - A(.2). H0 Pr(D>0 | D!=0) <= 1/2, H1 > 1/2. Exact paired sign test. Report probability and exact Clopper–Pearson interval plus natural-unit paired change. Consecutive reviews may repeat pressure. Separately inspect phase-centred |r|, lags 1 and 20.
3. Deeper drawdowns as the peak share rises: within each seed regress positive maximum peak-to-trough loss 100 max(1-S/current running peak) including initial post-burn price on c with intercept using all five settings. H0 E[slope]<=0, H1 >0. One-sample t on independent slopes; report pp per unit c. Serial liquidations can extend drawdowns. 
Check asymmetry and influence on the mean tests, report supporting paired nonparametric diagnostics, keep the primary tests. Holm controls the confirmatory family. Sensitivity, validation, placebo and mechanism analyses are descriptive with pointwise intervals, not a second family of discoveries.

**Sensitivity.** Repeat H1 at a=0,.04,.08,.12,.16,.20 with fixed calibration; a=0 is a strict signal-off placebo. Inspect dealer-off and no-imitation cases, extreme gains, fixed quantile and volatility-scaled diagnostics. Distinguish event frequency from event severity. Retain all outcomes even if negative. Results are causal only within the specified simulator.

---

*Zhilin Andrew used ChatGPT for formatting, editing and drafting parts of the text.*
