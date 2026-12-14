from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from src.market import Scenario,simulate
from src.experiment import reference,CS,A,OUT


def lag5(a):
    x, y = a[:-5], a[5:]
    x = x - x.mean(0)
    y = y - y.mean(0)
    return (x * y).mean(0) / (x.std(0) * y.std(0))


def compute(first, b=0.4):
    _, vol, q = reference()
    settings = [Scenario("audit", c, A, b) for c in CS]
    paths = simulate(settings, range(first, first + 160), vol)
    # Независимый пересчёт показателей из уровней цен.
    prices = 100 * np.exp(paths["log_price"][500:]).reshape(2001, 5, 160)
    r = np.log(prices[1:] / prices[:-1])
    draw = (1 - prices / np.maximum.accumulate(prices, axis=0)).max(0) * 100
    raw = lag5(np.abs(r))
    by_day = np.abs(r).reshape(400, 5, 5, 160)
    adj = lag5((by_day - by_day.mean(0)).reshape(r.shape))
    crash = (r < q).mean(0) * 100
    if first == 10000:
        orig = pd.read_csv(OUT / "runs.csv").query("group=='main'")
        for col, val in [("crash", crash), ("mdd", draw), ("acf5", raw), ("acf5_centered", adj)]:
            observed = orig.pivot(index="c", columns="seed", values=col)
            np.testing.assert_allclose(observed, val, rtol=0, atol=1e-10)
    return pd.DataFrame(dict(seed=np.arange(first, first + 160), batch=first,
                             crash=crash[-1] - crash[0], acf5=raw[-1] - raw[0], centered=adj[-1] - adj[0],
                             slope=np.polyfit(CS, draw, 1)[0], endpoint=draw[-1] - draw[0]))


def summarize(df, label):
    result = {"sample": label, "n": len(df)}
    for k in ("crash", "acf5", "centered", "slope", "endpoint"):
        x = df[k].to_numpy()
        lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        result.update({k: x.mean(), k + "_lo": lo, k + "_hi": hi})
    pos = (df.acf5 > 0).sum()
    nt = (df.acf5 != 0).sum()
    ci = stats.binomtest(pos, nt).proportion_ci(confidence_level=0.95, method="exact")
    result.update(sign=pos / nt, sign_lo=ci.low, sign_hi=ci.high, positive=pos, non_ties=nt)
    return result


if __name__=='__main__':
    starts=[10000,30000,*range(40000,41600,160)]
    data=[compute(x) for x in starts]
    rows=[summarize(d,str(s)) for d,s in zip(data,starts)]
    new=pd.concat(data[2:],ignore_index=True)
    assert new.seed.nunique()==1600 and new.seed.min()==40000 and new.seed.max()==41599
    rows.append(summarize(new,'followup'))
    totals=pd.DataFrame(rows)
    pd.concat(data,ignore_index=True).to_csv(OUT/'audit_pairs.csv',index=False)
    totals.to_csv(OUT/'audit.csv',index=False)
    print(totals[['sample','n','crash','sign','centered','slope','slope_lo','slope_hi','endpoint']].to_string(index=False))

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
