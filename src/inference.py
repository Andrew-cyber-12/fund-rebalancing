from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
BOOT_DRAWS = 20_000
BOOT_SEED = 20261213
SHARES = (0.2, 0.4, 0.6, 0.8, 1.0)
IMPACTS = (0.00, 0.04, 0.08, 0.12, 0.16, 0.20)
BASE = 0.12
SEEDS = np.arange(10_000, 10_160)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Expected a vector of valid probabilities")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    multiplied = p[order] * np.arange(len(p), 0, -1)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(multiplied))
    return adjusted


def _panel(df, group, a, metric):
    rows = df.loc[(df["group"] == group) & (df["a"] == a)]
    cols = SHARES if group == "main" else (SHARES[0], SHARES[-1])
    wide = rows.pivot(index="seed", columns="c", values=metric).sort_index()
    if not np.array_equal(wide.index, SEEDS) or set(wide.columns) != set(cols):
        raise ValueError(f"Unexpected seed or share grid for {group}, a={a}")
    block = wide.loc[:, list(cols)].to_numpy(dtype=float)
    if not np.isfinite(block).all():
        raise ValueError(f"Incomplete or nonfinite {metric} for {group}, a={a}")
    return block


def slopes(mdd):
    # Коэффициент наклона МНК для пяти равноотстоящих значений c от 0.2 до 1.
    return (mdd[:, 4] - mdd[:, 0]) + 0.5 * (mdd[:, 3] - mdd[:, 1])


def _mean_interval(d, resamples):
    means = d[resamples].mean(axis=1)
    return np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])


def sign_summary(d):
    pos, neg = int(np.sum(d > 0)), int(np.sum(d < 0))
    n = pos + neg
    if n:
        p = stats.binomtest(pos, n, p=0.5, alternative="greater").pvalue
        low, high = stats.binomtest(pos, n).proportion_ci(1 - ALPHA, method="exact")
        rate = pos / n
    else:
        rate, p, low, high = np.nan, 1.0, 0.0, 1.0
    return dict(positive=pos, negative=neg, ties=len(d) - n, sign_n=n,
                sign_prob=rate, sign_low=low, sign_high=high, p_sign=p)


def _test(label, metric, d, resamples):
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    lo, hi = _mean_interval(d, resamples)
    signs = sign_summary(d)
    if label == "H2":
        method = "paired exact sign"
        effect, low, high = signs["sign_prob"], signs["sign_low"], signs["sign_high"]
        statistic, df, p = signs["positive"], np.nan, signs["p_sign"]
    else:
        method = "paired t" if label == "H1" else "one-sample t on slopes"
        effect, low, high = mean, lo, hi
        if np.ptp(d) == 0:
            raise ValueError(f"{label} has no between-seed variance for a t-test")
        statistic, p = stats.ttest_1samp(d, 0.0, alternative="greater")
        df = n - 1

    leave_one_out = (d.sum() - d) / (n - 1)
    q1, median, q3 = np.quantile(d, [0.25, 0.50, 0.75])
    fence = 1.5 * (q3 - q1)
    outliers = (d < q1 - fence) | (d > q3 + fence)
    return dict(hypothesis=label, metric=metric, method=method, n=n,
                effect=effect, ci_low=low, ci_high=high, statistic=statistic,
                df=df, p_raw=p, mean=mean, mean_low=lo, mean_high=hi,
                sd=sd, se=sd / np.sqrt(n), median=median,
                skew=stats.skew(d, bias=False) if np.ptp(d) else np.nan,
                iqr_outliers=int(outliers.sum()), loo_min=leave_one_out.min(),
                loo_max=leave_one_out.max(), **signs)


def _contrast(group, a, panel, resamples):
    first, last = panel[:, 0], panel[:, -1]
    d = last - first
    low, high = _mean_interval(d, resamples)
    return dict(group=group, a=a, n=len(d), low_c_mean=first.mean(), high_c_mean=last.mean(),
                mean=d.mean(), ci_low=low, ci_high=high, sd=d.std(ddof=1),
                positive=int(np.sum(d > 0)), negative=int(np.sum(d < 0)),
                ties=int(np.sum(d == 0)))


def analyze(df, outdir):
    df = df.copy()

    df[["c", "a"]] = df[["c", "a"]].round(12)
    crash = _panel(df, "main", BASE, "crash")
    acf = _panel(df, "main", BASE, "acf5")
    mdd = _panel(df, "main", BASE, "mdd")
    n = len(crash)

    # При бутстрепе заново выбираем строки вместе со всеми сценариями одного seed.
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(n, size=(BOOT_DRAWS, n), dtype=np.int32)
    tests = pd.DataFrame([
        _test("H1", "crash", crash[:, -1] - crash[:, 0], draws),
        _test("H2", "acf5", acf[:, -1] - acf[:, 0], draws),
        _test("H3", "mdd", slopes(mdd), draws),
    ])
    tests.insert(10, "p_holm", holm(tests["p_raw"]))
    tests.insert(11, "reject", tests["p_holm"] <= ALPHA)

    rows = []
    for a in IMPACTS:
        panel = crash if a == BASE else _panel(df, "sensitivity", a, "crash")
        rows.append(_contrast("sensitivity", a, panel, draws))
    for group in ("no_dealer", "no_copy"):
        panel = _panel(df, group, BASE, "crash")
        rows.append(_contrast(group, BASE, panel, draws))
    sensitivity = pd.DataFrame(rows)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(outdir / "tests.csv", index=False)
    sensitivity.to_csv(outdir / "sensitivity.csv", index=False)
    return tests, sensitivity

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
