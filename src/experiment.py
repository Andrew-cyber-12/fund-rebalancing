from pathlib import Path
import numpy as np
import pandas as pd
from .market import Scenario,simulate,YEAR,BURN,KEEP,P0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
OUT.mkdir(exist_ok=True)
CS=(.2,.4,.6,.8,1.)
A=.12
TRAIN=range(2000,2040)
TEST=range(10000,10160)


def reference():
    data = pd.read_csv(ROOT / "data/gspc.csv", parse_dates=["Date"], index_col="Date")
    assert data.shape == (2306, 1) and data.index.is_monotonic_increasing and data.index.is_unique
    assert (data.GSPC > 0).all()
    daily = np.log(data.GSPC).diff().dropna()
    train = daily.loc[:"2011"]
    return daily, train.std(ddof=1) * np.sqrt(YEAR), train.quantile(0.01)


def calibrate():
    _, ann, _ = reference()
    grid = np.arange(0, 0.601, 0.02)
    markets = [Scenario("fit", 0.2, A, b) for b in grid]
    logp = simulate(markets, TRAIN, ann)["log_price"]
    vol = np.diff(logp[BURN:], axis=0).std(axis=0, ddof=1) * np.sqrt(YEAR) * 100
    mean = vol.reshape(len(grid), -1).mean(1)
    loss = np.abs(mean - 100 * ann)
    i = loss.argmin()
    pd.DataFrame(
        dict(b=grid, vol=mean, loss=loss, selected=(np.arange(len(grid)) == i).astype(int))
    ).to_csv(OUT / "fit.csv", index=False)
    print(f"Fixed training fit b={grid[i]} (mean simulated vol {mean[i]:.5f}%)", flush=True)
    return grid[i]


def design(b):
    return ([Scenario("main", c, A, b) for c in CS] +
            [Scenario("sensitivity", c, a, b) for a in (0.0, 0.04, 0.08, 0.16, 0.20) for c in (0.2, 1.0)] +
            [Scenario("no_dealer", c, A, b, dealer=0.0) for c in (0.2, 1.0)] +
            [Scenario("no_copy", c, A, b, copy=0.0) for c in (0.2, 1.0)])


def corr(x, y):
    u = x - x.mean(axis=0)
    v = y - y.mean(axis=0)
    return (u * v).sum(axis=0) / np.sqrt((u * u).sum(axis=0) * (v * v).sum(axis=0))


def facts(r, q):
    ac = lambda x, k: corr(x[k:], x[:-k])
    centered = r - r.mean(axis=0)
    s = r.std(axis=0, ddof=1)
    px = np.exp(np.vstack((np.zeros((1, r.shape[1])), r.cumsum(axis=0))))
    draw = 100 * (1.0 - px / np.maximum.accumulate(px, axis=0))
    ar = np.abs(r)
    adj = ar.copy()
    # Вычитаем среднее отдельно для каждого дня пятидневного цикла.
    for i in range(5):
        adj[i::5] -= ar[i::5].mean(axis=0)
    tail = max(1, len(r) // 100)
    return dict(vol=s * np.sqrt(YEAR) * 100, crash=100 * (r < q).mean(axis=0), gain=100 * (r > -q).mean(axis=0),
                mdd=draw.max(axis=0), lag1=ac(r, 1), acf1=ac(ar, 1), acf5=ac(ar, 5), acf20=ac(ar, 20),
                acf5_centered=ac(adj, 5), kurt=(centered**4).mean(axis=0) / r.var(axis=0)**2,
                es=-100 * np.sort(r, axis=0)[:tail].mean(axis=0), stdcrash=100 * (centered < -3 * s).mean(axis=0),
                leverage=corr(r[:-1], ar[1:]), daily_mean=100 * r.mean(axis=0))


def empirical():
    series, _, q = reference()
    rows = []
    for label, seg in [("train", series.loc[:"2011"]), ("holdout", series.loc["2012":]), ("whole", series)]:
        row = {k: v[0] for k, v in facts(seg.to_numpy()[:, None], q).items()}
        rows.append(dict(period=label, start=seg.index.min().date(), end=seg.index.max().date(),
                         days=len(seg), threshold=q * 100, **row))
    pd.DataFrame(rows).to_csv(OUT / "reference.csv", index=False)


def batch(scenarios, seeds, garch=None):
    _, ann, q = reference()
    data = simulate(scenarios, seeds, ann, garch=garch)
    r = np.diff(data["log_price"][BURN:], axis=0)
    assert r.shape == (KEEP, len(scenarios) * len(seeds))
    d = facts(r, q)
    fund = data["fund"][BURN:]
    d["fund_p99"] = 100 * np.quantile(-fund, 0.99, axis=0)
    d["fund_gross"] = 100 * np.abs(fund).mean(axis=0)
    d["sell_crash"] = 100 * ((r < q) & (fund < 0)).mean(axis=0)
    d["review_crash"] = 100 * (
        (r < q) & ((np.arange(BURN, BURN + KEEP)[:, None] - data["origin"]) % 5 == 0)
    ).mean(axis=0)
    d["max_imbalance"] = data["max_error"]
    d["hedge_sd"] = 100 * data["hedge"][BURN:].std(axis=0)
    d["rms_fund"] = 100 * np.sqrt(np.mean(fund**2, axis=0))
    return pd.DataFrame(dict(group=np.repeat([s.group for s in scenarios], len(seeds)),
                             seed=data["seeds"], c=np.repeat([s.c for s in scenarios], len(seeds)),
                             a=np.repeat([s.a for s in scenarios], len(seeds)), **d))


def experiment(b):
    scenarios = design(b)
    rows = []
    for group in [scenarios[:-2], scenarios[-2:]]:
        block = batch(group, TEST)
        print("Completed", len(block), "paths", flush=True)
        rows.append(block)
    df = pd.concat(rows, ignore_index=True)
    assert len(df) == 3040 and not df.isna().any().any()
    df.to_csv(OUT / "runs.csv", index=False)
    df.groupby(["group", "a", "c"]).mean().drop(columns="seed").to_csv(OUT / "means.csv")
    return df


if __name__=='__main__':
    empirical()
    experiment(calibrate())

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
